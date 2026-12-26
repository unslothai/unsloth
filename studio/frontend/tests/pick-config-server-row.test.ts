// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A plain chat pick loads with the server's saved settings, as an API load does: the Desktop app and
// a browser on one server have separate localStorage, so the local copy alone loaded one model two ways.

import assert from "node:assert/strict";
import test, { mock } from "node:test";

import {
  installLocalStorageFake,
  readSrc,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
const { store } = installLocalStorageFake();

const {
  DEFAULT_PER_MODEL_CONFIG,
  deletePerModelConfig,
  resolveInitialConfig,
  savePerModelConfig,
} = await import("../src/features/model-picker/model-config/per-model-config.ts");
const { PICK_OVERRIDE_TIMEOUT_MS, fromApiOverride, resolvePickConfig } = await import(
  "../src/features/model-picker/api/model-overrides.ts"
);
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");

const MODEL = "unsloth/Qwen4-35B-A3B-GGUF";
const VARIANT = "UD-IQ1_S";

const local = () => {
  const resolved = resolveInitialConfig(MODEL, VARIANT);
  return resolved.remembered ? resolved.config : null;
};
const pick = () => resolvePickConfig(MODEL, MODEL, VARIANT, local);

async function withServer<T>(
  resolved: Record<string, unknown> | null,
  run: () => Promise<T>,
  duringFetch?: () => void,
): Promise<{ result: T; urls: string[]; methods: string[] }> {
  const urls: string[] = [];
  const methods: string[] = [];
  setAuthFetchHandler((input, init) => {
    urls.push(input);
    methods.push(init?.method ?? "GET");
    duringFetch?.();
    return new Response(JSON.stringify({ overrides: {}, resolved }), { status: 200 });
  });
  try {
    return { result: await run(), urls, methods };
  } finally {
    setAuthFetchHandler(null);
  }
}

test("a client that never saved the model loads with the server's settings, and saves nothing", async () => {
  store.clear();
  const { result, urls, methods } = await withServer(
    { engram_precision: "Q8_0", custom_context_length: 8192, kv_cache_dtype: "q8_0" },
    pick,
  );
  assert.equal(result?.engramPrecision, "Q8_0");
  assert.equal(result?.customContextLength, 8192);
  assert.equal(result?.kvCacheDtype, "q8_0");
  // The server resolves the key (variant, bare repo, owner fallback), so it is asked with all three.
  const query = new URL(urls[0], "http://x").searchParams;
  assert.deepEqual(
    [query.get("model_id"), query.get("alias_id"), query.get("gguf_variant")],
    [MODEL, MODEL, VARIANT],
  );
  assert.deepEqual(methods, ["GET"]);
  assert.equal(store.get("unsloth_model_configs"), undefined, "the row must not become a local preference");
});

test("server settings are the whole config: a field they lack is the default, not the local value", async () => {
  store.clear();
  savePerModelConfig(MODEL, VARIANT, { ...DEFAULT_PER_MODEL_CONFIG, customContextLength: 4096, nBatch: 1024 });
  const { result } = await withServer({ custom_context_length: 16384 }, pick);
  assert.equal(result?.customContextLength, 16384);
  assert.equal(result?.nBatch, null);
});

test("a field cleared on the server is not revived by the Run settings panel's saved copy", async () => {
  store.clear();
  // The panel hydrates a loaded model's row into local storage (model-config-page's merge and save).
  const first = { engram_precision: "Q8_0", custom_context_length: 8192, kv_cache_dtype: "q8_0" };
  savePerModelConfig(MODEL, VARIANT, fromApiOverride(first, resolveInitialConfig(MODEL, VARIANT).config));
  const { result } = await withServer({ custom_context_length: 8192 }, pick);
  assert.equal(result?.engramPrecision ?? null, null);
  assert.equal(result?.kvCacheDtype ?? null, null);
  assert.equal(result?.customContextLength, 8192);
});

test("with no server settings this browser's settings load, as before", async () => {
  // The server keeps no record of a clear, so this also covers a row removed by another client.
  store.clear();
  savePerModelConfig(MODEL, VARIANT, { ...DEFAULT_PER_MODEL_CONFIG, customContextLength: 4096 });
  assert.equal((await withServer(null, pick)).result?.customContextLength, 4096);
  const argsOnly = await withServer({ llama_extra_args: ["--no-warmup"] }, pick);
  assert.equal(argsOnly.result?.customContextLength, 4096);
  store.clear();
  assert.equal((await withServer(null, pick)).result, null);
});

test("the local settings are read when the lookup settles", async () => {
  store.clear();
  savePerModelConfig(MODEL, VARIANT, { ...DEFAULT_PER_MODEL_CONFIG, customContextLength: 4096 });
  const { result } = await withServer(null, pick, () => deletePerModelConfig(MODEL, VARIANT));
  assert.equal(result, null, "a record forgotten during the lookup must not load");
});

test("an MLX row keeps its explicit Auto and its drafter", async () => {
  const { result } = await withServer(
    { speculative_type: "auto", spec_draft_model: "mlx-community/Drafter-4bit" },
    () => resolvePickConfig("mlx-community/Model-4bit", "mlx-community/Model-4bit", null, () => null),
  );
  assert.equal(result?.speculativeType, "auto");
  assert.equal(result?.specDraftModel, "mlx-community/Drafter-4bit");
});

test("launch flags stay local, so the row's are never sent past /load's shadowed-flag stripping", async () => {
  store.clear();
  savePerModelConfig(MODEL, VARIANT, { ...DEFAULT_PER_MODEL_CONFIG, llamaExtraArgs: ["--bar"] });
  const { result } = await withServer({ llama_extra_args: ["--foo"], n_batch: 512 }, pick);
  assert.equal(result?.nBatch, 512);
  assert.deepEqual(result?.llamaExtraArgs, ["--bar"]);

  store.clear();
  const fresh = await withServer({ llama_extra_args: ["--batch-size", "8"], n_batch: 512 }, pick);
  assert.equal(fresh.result?.nBatch, 512);
  assert.equal(fresh.result?.llamaExtraArgs, undefined);
  assert.equal((await withServer({ llama_extra_args: ["--foo"] }, pick)).result, null);

  savePerModelConfig(MODEL, VARIANT, { ...DEFAULT_PER_MODEL_CONFIG, customContextLength: 4096, llamaExtraArgs: null });
  const cleared = await withServer({ llama_extra_args: ["--foo"], n_batch: 512 }, pick);
  assert.equal(cleared.result?.llamaExtraArgs, null);
});

test("a local launch flag gives way to the server setting it would override", async () => {
  const flagsWith = async (llamaExtraArgs: string[], row: Record<string, unknown> | null) => {
    store.clear();
    savePerModelConfig(MODEL, VARIANT, { ...DEFAULT_PER_MODEL_CONFIG, customContextLength: 4096, llamaExtraArgs });
    return (await withServer(row, pick)).result?.llamaExtraArgs;
  };
  const row = { custom_context_length: 32768 };
  assert.deepEqual(await flagsWith(["-c", "4096", "--no-warmup"], row), ["--no-warmup"]);
  assert.deepEqual(await flagsWith(["-c", "4096"], row), []);
  assert.deepEqual(await flagsWith(["-c", "4096", "--no-warmup"], null), ["-c", "4096", "--no-warmup"]);
});

test("a failed request or a slow server falls back to the local settings", async () => {
  store.clear();
  savePerModelConfig(MODEL, VARIANT, { ...DEFAULT_PER_MODEL_CONFIG, nBatch: 256 });
  setAuthFetchHandler(() => new Response("nope", { status: 500 }));
  try {
    assert.equal((await pick())?.nBatch, 256);
  } finally {
    setAuthFetchHandler(null);
  }

  mock.timers.enable({ apis: ["setTimeout"] });
  setAuthFetchHandler(() => new Promise<Response>(() => {}));
  try {
    const pending = pick();
    // fetchLoadModelOverride awaits queued writes before it sends, so let that settle first.
    await new Promise((resolve) => setImmediate(resolve));
    mock.timers.tick(PICK_OVERRIDE_TIMEOUT_MS);
    assert.equal((await pending)?.nBatch, 256);
  } finally {
    setAuthFetchHandler(null);
    mock.timers.reset();
  }
});

test("a plain chat pick waits for the server settings before the Engram check and the load", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const start = page.indexOf("const handleCheckpointChange = useCallback(");
  const body = page.slice(start, page.indexOf("const handleModelPickerChange", start));
  // Run settings' own config and adopt-only opens skip the lookup.
  // The load id goes first: the server tries it before the alias, so an older alias row cannot shadow it.
  assert.match(
    body,
    /meta\?\.config \|\| meta\?\.adoptOnly\s*\? null\s*: resolvePickConfig\(\s*meta\?\.loadId \?\? value,\s*value,\s*meta\?\.ggufVariant,/,
  );
  assert.match(body, /\(\) => rememberedConfigFor\(\{ id: value, ggufVariant: meta\?\.ggufVariant \}\)/);
  assert.match(body, /config: meta\?\.config \?\? \(pickConfig \? await pickConfig : null\) \?\? undefined,/);
  // selectModel from another page bumps only the shared intent epoch, not this page's pick count.
  assert.ok(body.indexOf("const intentAtStart = readModelLoadEpochs().intent;") < body.indexOf("resolvePickConfig("));
  const guard = body.indexOf("readModelLoadEpochs().intent !== intentAtStart)");
  assert.ok(guard > 0, "a pick superseded during the lookup must not load");
  assert.ok(body.indexOf("userPickCountRef.current !== picksAtStart ||") > 0);
  assert.ok(guard < body.indexOf("await stageOrLoad(selection);"));
  // Both the staged Engram table and the load read selection.config first.
  assert.match(page, /selection\.config \?\? resolveInitialConfig\(selection\.id, selection\.ggufVariant\)\.config/);
  assert.match(page, /selection\.config \?\? rememberedConfigFor\(selection\)/);
});

test("a native file pick counts as a user pick, so an older pick still reading its settings yields", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const start = page.indexOf("const loadNativeModelIntent = useCallback(");
  const body = page.slice(start, page.indexOf("const handleNativeModelDropAutoLoad", start));
  const bump = body.indexOf("userPickCountRef.current += 1;");
  assert.ok(bump > 0 && bump < body.indexOf("await stageOrLoad({"));
});


test("a winning server row cannot inherit this browser’s stale local runtime profile",async()=>{
  store.clear();
  const runtime="00000000-0000-4000-8000-000000000001";
  savePerModelConfig(MODEL,VARIANT,{...DEFAULT_PER_MODEL_CONFIG,llamaRuntimeId:runtime});
  const winner=await withServer({custom_context_length:16384},pick);
  assert.equal(winner.result?.llamaRuntimeId,undefined);
  const flags=await withServer({llama_extra_args:["--no-mmap"]},pick);
  assert.equal(flags.result?.llamaRuntimeId,undefined);
  const explicit=await withServer({llama_runtime_id:"default"},pick);
  assert.equal(explicit.result?.llamaRuntimeId,"default");
  const noRow=await withServer(null,pick);
  assert.equal(noRow.result?.llamaRuntimeId,runtime);
});
