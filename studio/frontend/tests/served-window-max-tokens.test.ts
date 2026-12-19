// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register, stripTypeScriptTypes } from "node:module";
import test, { type TestContext } from "node:test";
import type * as chatRuntime from "../src/features/chat/stores/chat-runtime-store.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { store: storage } = installLocalStorageFake();
register("./thread-sampling-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const { useExternalProvidersStore } = await import(
  "../src/features/chat/stores/external-providers-store.ts"
);
const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");
const { learnServedWindows } = await import("../src/features/chat/served-windows.ts");
const {
  EXTERNAL_MAX_OUTPUT_TOKENS,
  externalRequestMaxTokens,
  getExternalMaxOutputTokens,
  listingReportsServedWindow,
} = await import("../src/features/chat/provider-capabilities.ts");

type RuntimeModule = typeof chatRuntime;
const runtimeUrl = new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url)
  .href;
const MODEL = "Qwen/Qwen3-32B";

test("a vLLM connection's Max Tokens reaches the window its server reports", () => {
  const conn = { id: "vllm-a", baseUrl: "http://gpu:8000/v1/" };
  assert.equal(getExternalMaxOutputTokens("vllm", MODEL, null, conn), EXTERNAL_MAX_OUTPUT_TOKENS);

  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  assert.equal(getExternalMaxOutputTokens("vllm", MODEL, null, conn), 120000);
  assert.equal(externalRequestMaxTokens("vllm", MODEL, null, 120000, conn), null);
  assert.equal(externalRequestMaxTokens("vllm", MODEL, null, 64000, conn), 64000);
  assert.equal(getExternalMaxOutputTokens("vllm", MODEL, 50000, conn), 50000);

  for (const other of [
    { id: "vllm-b", baseUrl: conn.baseUrl },
    { id: conn.id, baseUrl: "http://other:8000/v1" },
  ]) {
    assert.equal(
      getExternalMaxOutputTokens("vllm", MODEL, null, other),
      EXTERNAL_MAX_OUTPUT_TOKENS,
    );
  }
});

test("a hosted provider's range ignores a reported window", () => {
  const conn = { id: "openai-a", baseUrl: "https://api.openai.com/v1" };
  learnServedWindows(conn, [{ id: "some-model", context_length: 1_000_000 }]);
  assert.equal(
    getExternalMaxOutputTokens("openai", "some-model", null, conn),
    getExternalMaxOutputTokens("openai", "some-model", null),
  );
});

test("Remote Unsloth: Max sends no limit and reaches the remote's loaded context", () => {
  const conn = { id: "remote-a", baseUrl: "https://studio.example.com/v1" };
  assert.equal(
    externalRequestMaxTokens("unsloth_studio", MODEL, null, EXTERNAL_MAX_OUTPUT_TOKENS, conn),
    null,
  );
  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  assert.equal(getExternalMaxOutputTokens("unsloth_studio", MODEL, null, conn), 120000);
  learnServedWindows(conn, [{ id: MODEL, context_length: null }]);
  assert.equal(
    getExternalMaxOutputTokens("unsloth_studio", MODEL, null, conn),
    EXTERNAL_MAX_OUTPUT_TOKENS,
  );
});

test("only listings that carry a window are read for it", () => {
  for (const type of ["vllm", "llama_cpp", "custom", "sglang", "splash", "unsloth_studio"]) {
    assert.equal(listingReportsServedWindow(type), true, type);
  }
  for (const type of ["ollama", "openai", "openrouter", null]) {
    assert.equal(listingReportsServedWindow(type), false, String(type));
  }
});

async function boot(t: TestContext, providerId: string): Promise<RuntimeModule> {
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { rememberParamsPerModel: false };
  threadRows.reset();
  useExternalProvidersStore.setState({
    providers: [
      {
        id: providerId,
        providerType: "vllm",
        name: "vLLM",
        baseUrl: "http://gpu:8000/v1",
        models: [MODEL],
        createdAt: 0,
        updatedAt: 0,
      },
    ],
  });
  const runtime = (await import(
    `${runtimeUrl}?scenario=${encodeURIComponent(t.name)}`
  )) as RuntimeModule;
  t.after(() => runtime.flushPendingChatSettings());
  const store = runtime.useChatRuntimeStore;
  await store.getState().hydratePersistedSettings();
  return runtime;
}

function select(runtime: RuntimeModule, providerId: string, maxTokens: number): void {
  const store = runtime.useChatRuntimeStore;
  store.setState({
    params: {
      ...store.getState().params,
      checkpoint: buildExternalModelId(providerId, MODEL),
      maxTokens,
    },
  });
}

test("Max stays Max when the server's window is learned or changes", async (t) => {
  const runtime = await boot(t, "follow-max");
  const maxTokens = () => runtime.useChatRuntimeStore.getState().params.maxTokens;
  const conn = { id: "follow-max", baseUrl: "http://gpu:8000/v1" };
  select(runtime, conn.id, EXTERNAL_MAX_OUTPUT_TOKENS);

  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  assert.equal(maxTokens(), 120000);
  learnServedWindows(conn, [{ id: MODEL, context_length: 65536 }]);
  assert.equal(maxTokens(), 65536);
  learnServedWindows({ id: conn.id, baseUrl: "http://elsewhere:8000/v1" }, [
    { id: MODEL, context_length: 262144 },
  ]);
  assert.equal(maxTokens(), 65536);
});

test("a chosen Max Tokens is kept, and only comes down to fit", async (t) => {
  const runtime = await boot(t, "follow-chosen");
  const maxTokens = () => runtime.useChatRuntimeStore.getState().params.maxTokens;
  const conn = { id: "follow-chosen", baseUrl: "http://gpu:8000/v1" };
  select(runtime, conn.id, 8192);

  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  assert.equal(maxTokens(), 8192);
  learnServedWindows(conn, [{ id: MODEL, context_length: 4096 }]);
  assert.equal(maxTokens(), 4096);
});

test("a window learned before the model is selected still keeps Max as Max", async (t) => {
  const runtime = await boot(t, "learned-before");
  const store = runtime.useChatRuntimeStore;
  const conn = { id: "learned-before", baseUrl: "http://gpu:8000/v1" };
  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  store.setState({ params: { ...store.getState().params, checkpoint: "", maxTokens: 32768 } });

  select(runtime, conn.id, EXTERNAL_MAX_OUTPUT_TOKENS);
  assert.equal(store.getState().params.maxTokens, 120000);
  assert.equal(
    externalRequestMaxTokens("vllm", MODEL, null, store.getState().params.maxTokens, conn),
    null,
  );

  store.setState({ params: { ...store.getState().params, checkpoint: "" } });
  select(runtime, conn.id, 40000);
  assert.equal(store.getState().params.maxTokens, 40000);
});

test("opening run settings reads the window again", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(
    sheet,
    /if \(open && isExternalModel\) ensureServedWindow\(activeExternalProvider\);\s*\}, \[activeExternalProvider, isExternalModel, open\]\);/,
  );
});

test("a chosen value above the fallback survives a reload before the window is read", async (t) => {
  const runtime = await boot(t, "reload-order");
  const store = runtime.useChatRuntimeStore;
  const maxTokens = () => store.getState().params.maxTokens;
  const conn = { id: "reload-order", baseUrl: "http://gpu:8000/v1" };
  store.setState({ params: { ...store.getState().params, checkpoint: "", maxTokens: 64000 } });

  store.getState().setCheckpoint(buildExternalModelId(conn.id, MODEL));
  assert.equal(maxTokens(), 64000);

  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  assert.equal(maxTokens(), 64000);
  assert.equal(externalRequestMaxTokens("vllm", MODEL, null, maxTokens(), conn), 64000);
});

test("Max carries across models whose servers report different windows", async (t) => {
  const runtime = await boot(t, "max-carry");
  const store = runtime.useChatRuntimeStore;
  const small = { id: "max-carry", baseUrl: "http://gpu:8000/v1" };
  const OTHER = "Qwen/Qwen3-8B";
  const [row] = useExternalProvidersStore.getState().providers;
  useExternalProvidersStore.setState({ providers: [{ ...row, models: [MODEL, OTHER] }] });
  learnServedWindows(small, [
    { id: MODEL, context_length: 65536 },
    { id: OTHER, context_length: 120000 },
  ]);
  select(runtime, small.id, 65536);

  store.getState().setCheckpoint(buildExternalModelId(small.id, OTHER));
  assert.equal(store.getState().params.maxTokens, 120000);
  assert.equal(
    externalRequestMaxTokens("vllm", OTHER, null, store.getState().params.maxTokens, small),
    null,
  );

  select(runtime, small.id, 40000);
  store.getState().setCheckpoint(buildExternalModelId(small.id, OTHER));
  assert.equal(store.getState().params.maxTokens, 40000);
});

test("a chosen value survives a window that goes unknown and comes back", async (t) => {
  const runtime = await boot(t, "unloaded");
  const maxTokens = () => runtime.useChatRuntimeStore.getState().params.maxTokens;
  const conn = { id: "unloaded", baseUrl: "http://gpu:8000/v1" };
  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  select(runtime, conn.id, 64000);

  learnServedWindows(conn, [{ id: MODEL, context_length: null }]);
  assert.equal(maxTokens(), 64000);
  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  assert.equal(maxTokens(), 64000);

  select(runtime, conn.id, 120000);
  learnServedWindows(conn, [{ id: MODEL, context_length: null }]);
  learnServedWindows(conn, [{ id: MODEL, context_length: 120000 }]);
  assert.equal(maxTokens(), 120000);
});

test("the Max Tokens slider reaches a served window off the 64 grid", () => {
  const source = readSrc("features/model-picker/components/numeric-value-input.tsx");
  const fn = (name: string) => {
    const start = source.indexOf(`export function ${name}`);
    return stripTypeScriptTypes(source.slice(start, source.indexOf("\n}\n", start) + 3)).replace(
      "export ",
      "",
    );
  };
  type Snap = (value: number, step: number, min: number, max: number) => number;
  const [typed, snap] = new Function(
    `${fn("snapToStep")}\n${fn("snapSliderToStep")}; return [snapToStep, snapSliderToStep];`,
  )() as [Snap, Snap];
  // Typing the window, or more, commits the window itself.
  assert.equal(typed(50_000, 64, 64, 50_000), 50_000);
  assert.equal(typed(999_999, 64, 64, 50_000), 50_000);
  assert.equal(typed(49_990, 64, 64, 50_000), 49_984);
  // Radix hands over min + k*step: 49,984 on a 50,000 window from min 64, 49,985 from min 1.
  assert.equal(snap(49_984, 64, 64, 50_000), 50_000);
  assert.equal(snap(49_985, 64, 1, 50_000), 50_000);
  assert.equal(snap(49_920, 64, 64, 50_000), 49_920);
  assert.equal(snap(32_768, 64, 64, 32_768), 32_768);
  assert.equal(snap(32_704, 64, 64, 32_768), 32_704);
  assert.equal(snap(64, 64, 64, 100), 64);
  // Fractional steps: the grid point one step below max must stay selectable.
  assert.equal(snap(1.35, 0.05, 0.25, 1.4), 1.35);
  assert.equal(snap(0.9, 0.05, 0.25, 0.95), 0.9);
  assert.equal(snap(0.93, 0.01, 0, 0.94), 0.93);
  assert.equal(snap(1.4, 0.05, 0.25, 1.4), 1.4);
  assert.match(
    readSrc("features/chat/chat-settings-sheet.tsx"),
    /onChange\(snapSliderToStep\(v, step, min, max\)\)/,
  );
});
