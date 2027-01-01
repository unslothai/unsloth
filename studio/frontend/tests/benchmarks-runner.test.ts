// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import type * as Runner from "../src/features/benchmarks/api/bench-runner.ts";
import type * as ChatBase from "../src/features/benchmarks/api/chat-base.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import * as hold from "../src/features/benchmarks/lib/chat-hold.ts";
import * as transition from "../src/lib/account-transition.ts";
import * as managedEngine from "../src/lib/managed-engine.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";

type Body = Record<string, unknown>;
type Call = { path: string; body: Body; headers: Record<string, string>; keepalive: boolean };

const MODEL = "unsloth/Qwen3-0.6B-GGUF";
const TEMPLATE = "{{ messages }} custom";
const HOLDER = "sweep-test-holder";
const LOAD = "/api/inference/load";
const UNLOAD = "/api/inference/unload";
let calls: Call[] = [];
let status: Body = {};
/** Models kept loaded beside the primary, by the name a status is asked for. */
let kept: Record<string, Body> = {};
let onLoad: (body: Body, signal?: AbortSignal) => Promise<Body>;

const page = Object.assign(new EventTarget(), {
  // The 15 s hold after a restore must not keep the test process open.
  setTimeout: (fn: () => void, ms: number) => {
    const timer = setTimeout(fn, ms);
    if (ms === 15_000) timer.unref();
    return timer;
  },
  clearTimeout,
});
globalThis.window = page as unknown as Window & typeof globalThis;

let adopted: Body[] = [];
let snapshots = 0;
let deleted: { ids: string[]; deleteFiles?: boolean } | null = null;
let caps: Body = {};
let system: Body = {};
let hardware: Body = {};
let onChat: ((signal: AbortSignal) => Response) | null = null;
const chatState = {
  permissionMode: "ask",
  bypassPermissions: false,
  sandboxLevel: "high",
  activeGgufVariant: "Q4_K_M" as string | null,
  setCheckpoint: (id: string) => {
    chatState.params.checkpoint = id;
  },
  hydratePersistedSettings: async () => {},
  chatTemplateOverride: TEMPLATE as string,
  engramPrecision: "Q8_0",
  loadedLlamaExtraArgs: null as string[] | null,
  kvCacheDtype: null as string | null,
  customContextLength: null as number | null,
  loadedCustomContextLength: null as number | null,
  speculativeType: "auto",
  disableVision: false,
  gpuMemoryMode: "auto",
  gpuLayers: -1,
  reasoningBudget: -1,
  loadedReasoningBudget: -1,
  loadedReasoningBudgetRequested: -1,
  reasoningBudgetMessage: "",
  loadedReasoningBudgetMessage: "",
  loadedReasoningBudgetMessageRequested: "",
  nParallel: null as number | null,
  loadedParallelSlots: null as number | null,
  loadedEffectiveKvCacheDtype: null as string | null,
  params: {
    checkpoint: MODEL,
    temperature: 0.7,
    topP: 1,
    topK: 40,
    minP: 0,
    repetitionPenalty: 1,
    presencePenalty: 0,
  },
};
const record = (path: string, body: Body, init: { headers?: unknown; keepalive?: boolean } = {}) =>
  calls.push({
    path,
    body,
    headers: { ...(init.headers as Record<string, string>) },
    keepalive: init.keepalive === true,
  });
const chat = {
  useChatRuntimeStore: { getState: () => chatState, setState() {}, subscribe: () => () => {} },
  resolveInferenceCheckpointId: (st: Body) => st.active_model,
  isExternalModelId: (id: string) => id.startsWith("external::"),
  isSpeechOnlyStatus: () => false,
  applyActiveModelStatusToStore: (st: Body) => {
    adopted.push(st);
    chatState.chatTemplateOverride = String(st.chat_template_override ?? "");
    chatState.kvCacheDtype = (st.cache_type_kv ?? null) as string | null;
  },
  getInferenceStatus: async (_: unknown, model?: string) => ({ ...(kept[model ?? ""] ?? status) }),
  loadModel: async (body: Body, options: { signal?: AbortSignal; headers?: unknown }) => {
    record(LOAD, body, options);
    return onLoad(body, options.signal);
  },
  deleteChatThreads: async (ids: string[], args: { deleteFiles?: boolean }) => {
    deleted = { ids: [...ids], ...args };
    return [];
  },
  unloadModel: async (body: Body, headers: unknown) => void record(UNLOAD, body, { headers }),
};
type AuthFetch = typeof import("../src/features/auth/api.ts").authFetch;
let sessionTransport: AuthFetch | undefined;
let sessionPolicy: Body | undefined;
const authFetch = async (path: string, init: RequestInit = {}, options?: Parameters<AuthFetch>[2]) => {
  if (path === "/v1/chat/completions" && sessionTransport) return sessionTransport(path, init, options);
  record(path, init.body ? (JSON.parse(String(init.body)) as Body) : {}, {
    headers: init.headers,
    keepalive: init.keepalive,
  });
  if (path.startsWith("/api/benchmarks/capabilities")) return Response.json(caps);
  if (path === "/api/system") return Response.json(system);
  if (path === "/api/system/hardware") return Response.json(hardware);
  if (path !== "/v1/chat/completions") return Response.json({});
  if (onChat) return onChat(init.signal as AbortSignal);
  return completionResponse();
};

function completionResponse() {
  const chunk = {
    choices: [{ delta: { content: "hi" }, finish_reason: "stop" }],
    timings: { predicted_per_second: 50, predicted_n: 8 },
  };
  return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`);
}

const api = (name: string) => new URL(`../src/features/benchmarks/api/${name}.ts`, import.meta.url);
const runSettings = loadWithStubs<{ currentRuntimePerModelConfig: () => Body }>(
  new URL("../src/features/model-picker/model-config/apply-per-model-config.ts", import.meta.url),
  {
    "@/features/chat/stores/chat-runtime-store": {
      ...chat,
      normalizeSpeculativeType: (v: string | null) => v,
    },
    "@/hooks/gpu-tensor-split": {},
    "@/features/chat/presets/preset-policy": {},
    "./config-signature": {},
    "./per-model-config": {},
  },
);
let flags: Body | null = null;
/** Settings chat saved for a model, by the name it is loaded under. */
let saved: Record<string, Body> = {};
let account = "alice";
Object.assign(page, {
  localStorage: { getItem: (key: string) => key === transition.BROWSER_ACCOUNT_KEY ? account : null },
});
const benchmarkAccount = loadWithStubs<typeof import("../src/features/benchmarks/lib/benchmark-account.ts")>(
  new URL("../src/features/benchmarks/lib/benchmark-account.ts", import.meta.url),
  {
    "@/features/auth": { authFetch, hasAuthToken: () => true },
    "@/lib/account-transition": transition,
  },
);
const chatBase = loadWithStubs<typeof ChatBase>(api("chat-base"), {
  "../lib/benchmark-account": benchmarkAccount,
  "@/features/chat": chat,
  "@/features/hub": { servedCheckpoint: (_: unknown, id: string) => id },
  "@/features/model-picker": {
    ...runSettings,
    resolveResidentInitialConfig: (id: string, variant: string | null) => {
      const config = saved[`${id}:${variant}`];
      return { config: config ?? {}, remembered: Boolean(config) };
    },
    resolvePickConfig: async (_: string, __: string, ___: string | null, local: () => Body | null) => local(),
  },
  "@/features/model-picker/api/llama-flags": { loadManagedLlamaFlags: async () => flags },
  react: {},
  "zustand/react/shallow": {},
  "../lib/bench-math": math,
});
const { runBenchmark } = loadWithStubs<typeof Runner>(api("bench-runner"), {
  "../lib/benchmark-account": benchmarkAccount,
  "@/features/chat": chat,
  "@/lib/managed-engine": managedEngine,
  "@/lib/keepalive-budget": { isUnderKeepaliveBudget: () => true },
  "../lib/machine-gpus": { machineGpus: () => ({ usedGb: null }) },
  "./chat-session": {
    createReplyRecorder: () => ({ add() {}, content: () => [], toolNames: () => [] }),
    snapshotChatTurn: async () => {
      snapshots++;
      return { fields: { enable_tools: true }, system: null, features: { tools: ["python"] } };
    },
    sessionTurnFields: async (_: unknown, history: unknown[], id: string) => ({
      session_id: id,
      messages: history,
      // Simulate a stale body returned by the asynchronous history builder.
      permission_mode: "full",
      bypass_permissions: true,
      confirm_tool_calls: false,
      sandbox_level: "low",
      ...sessionPolicy,
    }),
    userMessage: (id: string) => ({ id }),
    assistantMessage: (id: string) => ({ id }),
  },
  "../lib/chat-hold": hold,
  "./chat-base": chatBase,
  "../lib/bench-math": math,
});

const loaded = async () => ({ model: MODEL });
/** A load that only ends when its request is dropped, as a slow one does for the page. */
const hangs = (signal?: AbortSignal) =>
  new Promise<Body>((_, reject) =>
    signal?.addEventListener("abort", () => reject(signal.reason), { once: true }),
  );
const loads = () => calls.filter((c) => c.path === LOAD);
const KV_ROWS = [{ label: "f16", load: { cache_type_kv: "f16" } }];

function run(
  patch: Partial<math.BenchConfig> = {},
  signal = new AbortController().signal,
  events: Partial<Runner.RunnerEvents> = {},
) {
  const config = {
    sweep: "kv",
    variants: KV_ROWS,
    baseline: null,
    promptSet: "custom",
    customPrompt: "hello",
    rotatePrompts: false,
    maxTokens: 8,
    warmup: 0,
    repetitions: 1,
    temperature: 0.7,
    seed: 1,
    restoreAfter: true,
    ...patch,
  } as math.BenchConfig;
  const quiet = { onStart() {}, onOutcome() {}, onResult() {}, onProgress() {} };
  return runBenchmark(config, { ...quiet, ...events, leaseHolder: HOLDER }, signal);
}

beforeEach(() => {
  account = "alice";
  calls = [];
  onLoad = loaded;
  onChat = null;
  sessionTransport = undefined;
  sessionPolicy = undefined;
  chatState.permissionMode = "ask";
  chatState.bypassPermissions = false;
  chatState.sandboxLevel = "high";
  kept = {};
  caps = {};
  saved = {};
  chatState.disableVision = false;
  system = {};
  hardware = {};
  adopted = [];
  chatState.params.checkpoint = MODEL;
  chatState.chatTemplateOverride = TEMPLATE;
  chatState.loadedLlamaExtraArgs = null;
  chatState.nParallel = null;
  chatState.customContextLength = chatState.loadedCustomContextLength = null;
  chatState.kvCacheDtype = null;
  chatState.loadedParallelSlots = null;
  chatState.loadedEffectiveKvCacheDtype = null;
  chatState.reasoningBudget = chatState.loadedReasoningBudget = -1;
  chatState.reasoningBudgetMessage = chatState.loadedReasoningBudgetMessage = "";
  flags = { defaultParallelSlots: 2, parallelSlotsClamped: false };
  status = {
    active_model: MODEL,
    gguf_variant: "Q4_K_M",
    is_gguf: true,
    chat_template_override: TEMPLATE,
  };
});

test("rows and the restore keep chat's custom template and Engram precision", async () => {
  const { outcomes } = await run();
  assert.equal(outcomes[0].state, "done");
  assert.equal(loads().length, 2);
  for (const { body } of loads()) {
    assert.equal(body.chat_template_override, TEMPLATE);
    assert.equal(body.engram_precision, "Q8_0");
  }
});

test("a tab opened on Benchmarks takes the loaded model's settings before the first row", async () => {
  chatState.params.checkpoint = "";
  chatState.chatTemplateOverride = "";
  await run();
  assert.equal(adopted.length, 1);
  assert.deepEqual(loads().map((c) => c.body.chat_template_override), [TEMPLATE, TEMPLATE]);
});

test("a model reloaded elsewhere is restored with its new settings, not the sheet's old ones", async () => {
  chatState.kvCacheDtype = "f16";
  status = { ...status, cache_type_kv: "q8_0" };
  await run({ sweep: "context", variants: [{ label: "4K", load: { max_seq_length: 4096 } }] });
  assert.deepEqual(loads().map((c) => c.body.cache_type_kv), ["q8_0", "q8_0"]);
});

test("a context this tab forgot is restored, and one set back to Auto is not", async () => {
  const restored = () => loads().at(-1)?.body.max_seq_length;
  status = { ...status, requested_context_length: 4096, context_length: 4096 };
  // The run says what its rows loaded with, not the Auto this tab shows.
  assert.equal(recorded(await run()).max_seq_length, "4K");
  assert.equal(restored(), 4096);
  status = { ...status, requested_context_length: 0 };
  assert.equal(recorded(await run()).max_seq_length, "Auto");
  assert.equal(restored(), 0);
  // An edit made on the page and not loaded yet.
  chatState.loadedCustomContextLength = 4096;
  status = { ...status, requested_context_length: 4096 };
  await run();
  assert.equal(restored(), 0);
});

test("a run on Vulkan records the card that held the model", async () => {
  // Read off a PC with both cards: Vulkan lists the small one first, torch may list either first.
  const card = (index: number, name: string, gb: number) => ({ index, name, memory_total_gb: gb });
  const small = card(0, "AMD Radeon RX6500 XT", 3.98);
  const big = card(1, "AMD Radeon RX 5700 XT", 7.98);
  const recorded = async (held: Body | null) => {
    status = { ...status, resident_vulkan_mib: held };
    const { meta } = await run();
    return [meta.gpu, meta.vramGb];
  };
  hardware = { gpu: { gpu_name: small.name, vram_total_gb: small.memory_total_gb } };
  system = { inference_gpu: { available: true, devices: [small, big] } };
  assert.deepEqual(await recorded({ "1": 973 }), [big.name, 7.98]);
  assert.deepEqual((await recorded({ "0": 200, "1": 973 }))[0], `${small.name} + ${big.name}`);
  system = { inference_gpu: { available: true, devices: [big, { ...big, index: 2 }] } };
  assert.deepEqual(await recorded({ "1": 500, "2": 500 }), [`2× ${big.name}`, 15.96]);
  // The card list failed to load: no name beats the wrong one.
  system = {};
  assert.deepEqual(await recorded({ "1": 973 }), [null, null]);
  // Off Vulkan nothing says which card, so torch's name stays.
  assert.deepEqual(await recorded(null), [small.name, 3.98]);
});

test("another model runs without chat's template, and the restore still has it", async () => {
  onLoad = async (body) => {
    status = { ...status, active_model: body.model_path };
    return loaded();
  };
  await run({ tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" });
  const [swap, row, restore] = loads().map((c) => c.body);
  assert.equal(swap.chat_template_override ?? null, null);
  assert.equal(row.chat_template_override ?? null, null);
  assert.equal(restore.model_path, MODEL);
  assert.equal(restore.chat_template_override, TEMPLATE);
});

test("Stop during a load cancels that load on the server before the restore", async () => {
  const stop = new AbortController();
  onLoad = async (_, signal) => {
    if (loads().length > 1) return loaded();
    setImmediate(() => stop.abort());
    return hangs(signal);
  };
  await run({}, stop.signal);
  const order = calls.filter((c) => c.path === LOAD || c.path === UNLOAD);
  assert.deepEqual(order.map((c) => c.path), [LOAD, UNLOAD, LOAD]);
  const cancel = order[1];
  assert.equal(cancel.body.cancel_load_request_id, loads()[0].body.load_request_id);
  assert.equal(cancel.headers["X-Unsloth-Bench-Lease"], HOLDER);
});

test("a failed status read after loading loses only the unverified row", async () => {
  const read = chat.getInferenceStatus;
  chat.getInferenceStatus = async (...args) => {
    if (loads().length === 2) throw new Error("Status unavailable (503)");
    return read(...args);
  };
  try {
    onLoad = async (body) => {
      status = { ...status, cache_type_kv: body.cache_type_kv };
      return loaded();
    };
    const variants = math.sweepVariants("kv");
    const result = await run({ variants });
    assert.deepEqual(result.outcomes.map((o) => o.state), ["done", "error", "done"]);
    assert.match(result.outcomes[1].reason ?? "", /Status unavailable/);
    assert.deepEqual(result.results.map((r) => r.variant), [variants[0].label, variants[2].label]);
    assert.equal(calls.filter((c) => c.path === "/v1/chat/completions").length, 2);
    assert.equal(loads().length, 4);
    assert.equal(loads().at(-1)?.body.cache_type_kv, null);
    assert.ok(result.finishedAt);
  } finally {
    chat.getInferenceStatus = read;
  }
});

test("a load past its time limit does not skip the rows after it", async () => {
  const real = page.setTimeout;
  // Only the 8-minute load limit is shortened.
  page.setTimeout = (fn, ms) => real(fn, ms === 480_000 ? 10 : ms);
  onLoad = async (_, signal) => (loads().length === 1 ? hangs(signal) : loaded());
  const variants = [8192, 16384].map((n) => ({ label: `${n}`, load: { max_seq_length: n } }));
  try {
    status = { ...status, context_length: 16384 };
    const { outcomes } = await run({ sweep: "context", variants });
    assert.equal(outcomes[0].state, "error");
    assert.doesNotMatch(outcomes[0].reason ?? "", /out of memory/);
    assert.equal(loads()[1].body.max_seq_length, 16384);
  } finally {
    page.setTimeout = real;
  }
});

test("a peer reload after sign-in cannot restore or generate under the new account", async () => {
  onLoad = async () => {
    account = "bob";
    page.dispatchEvent(new Event("pagehide"));
    return loaded();
  };
  await assert.rejects(run(), /benchmark account changed/);
  assert.equal(loads().length, 1);
  assert.equal(calls.some((c) => c.keepalive || c.path === "/v1/chat/completions"), false);
});

test("a tab closed mid-sweep sends the restore as it goes, and only then", async () => {
  onLoad = async () => {
    if (loads().length === 1) page.dispatchEvent(new Event("pagehide"));
    return loaded();
  };
  await run();
  const closing = loads().filter((c) => c.keepalive);
  assert.equal(closing.length, 1);
  assert.equal(closing[0].body.chat_template_override, TEMPLATE);
  assert.equal(closing[0].body.model_path, MODEL);
  assert.equal(closing[0].headers["X-Unsloth-Bench-Lease"], HOLDER);
  const before = calls.length;
  page.dispatchEvent(new Event("pagehide"));
  assert.equal(calls.length, before);
});

test("the close handler is reported before anything loads, so the store can release after it", async () => {
  // The store registered its release before the runner started, and moves it on this event.
  let restoresBefore = -1;
  const release = () => {
    restoresBefore = loads().filter((c) => c.keepalive).length;
  };
  page.addEventListener("pagehide", release);
  onLoad = async (body) => {
    status = { active_model: body.model_path, gguf_variant: "Q4_K_M", is_gguf: true };
    if (loads().length === 1) page.dispatchEvent(new Event("pagehide"));
    return loaded();
  };
  const onCloseHandled = () => {
    page.removeEventListener("pagehide", release);
    page.addEventListener("pagehide", release);
  };
  try {
    await run({ tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" }, undefined, { onCloseHandled });
  } finally {
    page.removeEventListener("pagehide", release);
  }
  assert.equal(restoresBefore, 1);
});

test("a GGUF from the desktop file picker is refused before anything loads", async () => {
  status = { ...status, native_load_id: "abc" };
  await assert.rejects(run(), /opened with the file picker/);
  const other = { tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" };
  await assert.rejects(run(other), /opened with the file picker/);
  assert.equal(loads().length, 0);
  // Another model with no restore never reloads it.
  onLoad = async (body) => {
    status = { active_model: body.model_path, gguf_variant: "Q4_K_M", is_gguf: true };
    return loaded();
  };
  const { outcomes } = await run({ ...other, restoreAfter: false });
  assert.equal(outcomes[0].state, "done");
});

test("a sweep never replaces a model on another backend that it could not put back", async () => {
  const swap = { tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" };
  for (const other of [{ is_gguf: false, load_in_4bit: false }, { engine: "strata" }]) {
    status = { active_model: MODEL, gguf_variant: null, is_gguf: true, ...other };
    await assert.rejects(run(swap), /can't put it back/);
    await assert.rejects(run(), /runs on another backend/);
    assert.equal(loads().length, 0);
  }
  onLoad = async (body) => {
    status = { active_model: body.model_path, gguf_variant: "Q4_K_M", is_gguf: true };
    return loaded();
  };
  const { outcomes } = await run({ ...swap, restoreAfter: false });
  assert.equal(outcomes[0].state, "done");
});

test("a KV sweep keeps chat's ngram tuning on every row", async () => {
  chatState.loadedLlamaExtraArgs = math.ngramArgs({ match: 12, min: 8 });
  await run();
  for (const { body } of loads())
    assert.deepEqual(body.llama_extra_args, chatState.loadedLlamaExtraArgs);
});

test("a row that fails on a tool approval closes its open stream before the next load", async () => {
  let reply: AbortSignal | undefined;
  onChat = (signal) => {
    reply = signal;
    const event = { type: "tool_start", tool_name: "python", awaiting_confirmation: true };
    return new Response(
      new ReadableStream({
        start: (c) => c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`)),
      }),
    );
  };
  onLoad = async () => {
    if (reply) assert.equal(reply.aborted, true);
    return loaded();
  };
  const { outcomes } = await run();
  assert.match(outcomes[0].reason ?? "", /waiting for approval/);
  assert.equal(reply?.aborted, true);
  assert.equal(loads().length, 2);
});

test("a slots sweep judges its one-slot row on wall time, as it does the others", async () => {
  // Wall time is similar. The two-slot decode rate alone would fall
  // below a fifth of the first row, even after accounting for both streams.
  let first = true;
  onChat = () => {
    const chunk = {
      choices: [{ delta: { content: "hi" }, finish_reason: "stop" }],
      timings: { predicted_per_second: first ? 4000 : 200, predicted_n: 8 },
    };
    first = false;
    return new Response(
      new ReadableStream({
        start: (c) =>
          void setTimeout(() => {
            c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`));
            c.close();
          }, 50),
      }),
    );
  };
  const variants = [1, 2].map((n) => ({ label: `${n}`, load: { n_parallel: n } }));
  const { outcomes } = await run({ sweep: "parallel", variants });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "done"]);
});

test("a picked model kept loaded beside the primary is the one measured", async () => {
  const other = "unsloth/other-GGUF";
  kept[`${other}:Q8_0`] = { active_model: other, gguf_variant: "Q8_0", is_gguf: true };
  const result = await run({ tuneModel: other, tuneVariant: "Q8_0" });
  assert.equal(result.model, other);
  assert.deepEqual(loads().map((c) => c.body.model_path), [other, other, MODEL]);
});

test("a picked model loads with its own Vision setting, not the one chat's model has", async () => {
  const other = "unsloth/other-GGUF";
  const vision = async () => {
    calls = [];
    status = { ...status, active_model: MODEL };
    const { base } = await run({ tuneModel: other, tuneVariant: "Q8_0" });
    return [loads().map((c) => c.body.disable_vision), base?.find((b) => b.field === "disable_vision")?.value];
  };
  onLoad = async (body) => {
    status = { ...status, active_model: body.model_path, gguf_variant: body.gguf_variant };
    return loaded();
  };
  chatState.disableVision = true;
  assert.deepEqual(await vision(), [[false, false, true], "on"]);
  saved[`${other}:Q8_0`] = { disableVision: true };
  chatState.disableVision = false;
  assert.deepEqual(await vision(), [[true, true, false], "off"]);
});

test("Benchmarks reads chat's own model, not the primary one", async () => {
  const mine = "unsloth/mine-GGUF";
  chatState.params.checkpoint = mine;
  kept[mine] = kept[`${mine}:Q4_K_M`] = { active_model: mine, gguf_variant: "Q4_K_M", is_gguf: true };
  await run();
  assert.equal(chatState.params.checkpoint, mine);
  assert.deepEqual(loads().map((c) => c.body.model_path), [mine, mine]);
});

test("an ngram sweep skips the combined rows a legacy build would run identically", async () => {
  caps = { ngram_mod_flavor: "legacy" };
  const step = (min: number) => math.ngramArgs({ match: 24, min });
  const variants = [
    { label: "ngram", load: { speculative_type: "ngram", llama_extra_args: step(8) } },
    { label: "both", load: { speculative_type: "mtp+ngram", llama_extra_args: step(8) } },
  ];
  onLoad = async (body) => {
    status = { ...status, speculative_type: body.speculative_type };
    return loaded();
  };
  const legacy = await run({ sweep: "ngram", variants });
  assert.deepEqual(legacy.outcomes.map((o) => o.state), ["done", "skipped"]);
  caps = { ngram_mod_flavor: "new" };
  const current = await run({ sweep: "ngram", variants });
  assert.deepEqual(current.outcomes.map((o) => o.state), ["done", "done"]);
});

test("a chat-session sweep reads chat once and gives each conversation its own sandbox", async () => {
  snapshots = 0;
  const finished = await run({ promptSet: "session", repetitions: 2 });
  assert.equal(snapshots, 1);
  assert.deepEqual(finished.meta.chat, { tools: ["python"] });
  const completions = calls.filter((c) => c.path === "/v1/chat/completions");
  for (const { body } of completions) {
    assert.equal(body.permission_mode, "ask");
    assert.equal(body.bypass_permissions, false);
    assert.equal(body.confirm_tool_calls, true);
    assert.equal(body.sandbox_level, "high");
  }
  const turns = completions.map((c) => String(c.body.session_id));
  const ids = [...new Set(turns)];
  assert.ok(ids.length > 1);
  for (const id of ids) assert.equal(turns.filter((x) => x === id).length, math.SESSION_TURNS);
  assert.deepEqual(deleted, { ids, deleteFiles: true });
});

// Use the real retry loop. Change policy only while the transport is waiting.
for (const via of ["refresh", "Desktop", "refresh then Desktop"]) {
  for (const change of ["Ask", "High", "unchanged"]) {
    test("session retry via " + via + " with policy " + change, async (t) => {
      const refresh = via !== "Desktop";
      const desktop = via !== "refresh";
      const mode = refresh ? "off" : "auto";
      chatState.permissionMode = mode;
      chatState.sandboxLevel = "low";
      sessionPolicy = { permission_mode: mode, bypass_permissions: false, confirm_tool_calls: undefined };
      let token = "old";
      sessionTransport = loadWithStubs<{ authFetch: AuthFetch }>(
        new URL("../src/features/auth/api.ts", import.meta.url),
        {
          "@/lib/account-transition": { accountTransitionPending: () => false },
          "@/lib/api-base": { apiUrl: (path: string) => path, isTauri: desktop, getApiPort: () => null },
          "./session": {
            getAuthToken: () => token, getRefreshToken: () => "refresh", getAuthSessionMark: () => null,
            mustChangePassword: () => false, setMustChangePassword() {},
            storeAuthTokens: (access: string) => { token = access; },
          },
        },
      ).authFetch;
      let waited = 0;
      const duringWait = () => {
        waited++;
        if (change === "Ask") chatState.permissionMode = "ask";
        if (change === "High") chatState.sandboxLevel = "high";
      };
      const timer = globalThis.setTimeout;
      if (desktop) {
        t.mock.method(globalThis, "setTimeout", (fn: () => void, ms: number) =>
          ms === 250 ? timer(() => { duringWait(); fn(); }, 0) : timer(fn, ms),
        );
      }
      const attempts: string[] = [];
      t.mock.method(globalThis, "fetch", async (path: string, init: RequestInit) => {
        if (path === "/api/auth/refresh") {
          await Promise.resolve();
          if (!desktop) duringWait();
          return Response.json({ access_token: "new", refresh_token: "rotated", must_change_password: false });
        }
        assert.equal(path, "/v1/chat/completions");
        attempts.push(String(init.body));
        if (refresh && attempts.length === 1) return new Response(null, { status: 401 });
        assert.equal(new Headers(init.headers).get("Authorization"), refresh ? "Bearer new" : "Bearer old");
        if (desktop && attempts.length === (refresh ? 2 : 1)) throw new TypeError("connection lost");
        return completionResponse();
      });

      const { outcomes } = await run({ promptSet: "session" });
      assert.equal(waited, 1);
      assert.equal(JSON.parse(attempts[0]).permission_mode, mode);
      assert.equal(JSON.parse(attempts[0]).sandbox_level, "low");
      const failures = Number(refresh) + Number(desktop);
      if (change === "unchanged") {
        assert.equal(outcomes[0].state, "done");
        assert.equal(attempts.length, failures + math.SESSION_TURNS);
        assert.equal(attempts[failures], attempts[0]);
      } else {
        assert.equal(outcomes[0].state, "error");
        assert.match(outcomes[0].reason ?? "", /permissions changed/);
        assert.equal(attempts.length, failures);
      }
    });
  }
}

test("a downgrade after a failed row survives the runner's delayed release", async (t) => {
  const releases: (() => void)[] = [];
  const schedule = page.setTimeout;
  t.mock.method(page, "setTimeout", (fn: () => void, ms: number) => {
    if (ms !== 15_000) return schedule(fn, ms);
    const timer = schedule(fn, ms);
    clearTimeout(timer);
    releases.push(fn);
    return timer;
  });
  t.mock.method(chat.useChatRuntimeStore, "setState", (patch: Body) => Object.assign(chatState, patch));
  chatState.permissionMode = "full";
  chatState.bypassPermissions = true;
  onChat = () => new Response(null, { status: 500 });
  const { outcomes } = await run({ promptSet: "session" });
  assert.equal(outcomes[0].state, "error");
  assert.equal(releases.length, 1);
  chatState.permissionMode = "ask";
  chatState.bypassPermissions = false;
  releases[0]();
  assert.equal(chatState.permissionMode, "ask");
  assert.equal(chatState.bypassPermissions, false);
});

test("a context row whose KV fell back at start-up is skipped, with chat's KV set by hand", async () => {
  chatState.kvCacheDtype = "q4_0";
  status = { ...status, cache_type_kv: "q4_0", cache_type_kv_served: "q4_0" };
  onLoad = async (body) => {
    const fell = body.max_seq_length === 16384;
    status = { ...status, context_length: body.max_seq_length, cache_type_kv_served: fell ? "q4_0/f16" : "q4_0" };
    return loaded();
  };
  const rows = [8192, 16384].map((n) => ({ label: String(n), load: { max_seq_length: n } }));
  const { outcomes } = await run({ sweep: "context", variants: rows });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "skipped"]);
  assert.match(outcomes[1].reason ?? "", /KV q4_0\/f16 instead of the q4_0/);
});

const recorded = (r: math.BenchRun) => Object.fromEntries(r.base!.map((b) => [b.field, b.value]));

test("a reasoning budget the environment set stays unset on every row and the restore", async () => {
  // The Run settings page shows what was asked for: unlimited.
  chatState.reasoningBudget = chatState.loadedReasoningBudget = 2048;
  chatState.reasoningBudgetMessage = chatState.loadedReasoningBudgetMessage = "Wrap up.";
  const finished = await run();
  assert.equal(loads().length, 2);
  for (const { body } of loads()) {
    assert.equal(body.reasoning_budget, -1);
    assert.equal(body.reasoning_budget_message, "");
  }
  assert.equal(recorded(finished).reasoning_budget, "unlimited");
  assert.equal("reasoning_budget_message" in recorded(finished), false);
});

test("a slot count this tab forgot is kept on every row and the restore", async () => {
  status = { ...status, requested_parallel_slots: 4, parallel_slots: 4 };
  assert.equal(recorded(await run()).n_parallel, "4");
  assert.deepEqual(loads().map((c) => c.body.n_parallel), [4, 4]);
});

test("default slots are restored as Auto, and so is a count nothing can tell from the default", async () => {
  // The row holds the served count, so only the restore says what the model goes back to.
  const restored = () => loads().at(-1)?.body.n_parallel;
  status = { ...status, requested_parallel_slots: 2, parallel_slots: 2 };
  await run();
  assert.equal(restored(), null);
  status = { ...status, requested_parallel_slots: 4 };
  for (flags of [null, { defaultParallelSlots: 1, parallelSlotsClamped: true }]) {
    await run();
    assert.equal(restored(), null);
  }
});

test("a run records blank settings as the Run settings page shows them", async () => {
  chatState.loadedEffectiveKvCacheDtype = "q8_0";
  chatState.loadedParallelSlots = 2;
  const own = recorded(await run());
  assert.equal(own.cache_type_kv, "Auto (q8_0)");
  assert.equal(own.n_parallel, "Auto (2)");
  assert.equal(own.load_mode, "Auto");
  assert.equal(own.chat_template_override, "Custom");
  assert.equal(own.engram_precision, "Q8_0");
  // Another model loads without them, and chat's server says nothing about it.
  onLoad = async (body) => {
    status = { ...status, active_model: body.model_path };
    return loaded();
  };
  const other = recorded(await run({ tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" }));
  assert.equal(other.cache_type_kv, "Auto");
  assert.equal(other.n_parallel, "Auto");
  assert.equal("chat_template_override" in other, false);
  assert.equal("engram_precision" in other, false);
});

test("an account switch during a retry blocks the old request before resend", async () => {
  let attempts = 0;
  sessionTransport = async (_path, _init, options) => {
    attempts++;
    await Promise.resolve();
    account = "bob";
    options?.beforeRetry?.();
    attempts++;
    return completionResponse();
  };
  const { outcomes } = await run({ promptSet: "session" });
  assert.equal(attempts, 1);
  assert.match(outcomes[0].reason ?? "", /benchmark account changed/);
  assert.equal(loads().length, 1);
});

for (const delayed of ["status", "hydration", "unmount", "selection"]) {
  test("a stale model poll cannot overwrite Chat after delayed " + delayed, async () => {
    let tick!: () => void;
    let resolve!: () => void;
    const barrier = new Promise<void>((done) => { resolve = done; });
    const original = chatState.hydratePersistedSettings;
    let first = true;
    chatState.hydratePersistedSettings = async () => {
      if (first && delayed !== "status") {
        first = false;
        await barrier;
      }
    };
    Object.assign(page, { setInterval: (fn: () => void) => { tick = fn; }, clearInterval() {} });
    let reads = 0;
    const { BenchmarksPage } = loadWithStubs<typeof import("../src/features/benchmarks/benchmarks-page.tsx")>(
      new URL("../src/features/benchmarks/benchmarks-page.tsx", import.meta.url),
      loose({
        react,
        "react/jsx-runtime": { jsx: () => null, jsxs: () => null },
        "@/features/chat": chat,
        "./lib/bench-math": math,
        "./stores/benchmarks-store": {
          useBenchmarksStore: (select: (s: Body) => unknown) =>
            select({ config: { sweep: "spec" }, runsLoaded: true, loaded: {}, runs: [] }),
        },
        "./api/chat-base": {
          ...chatBase,
          getChatModelStatus: async () => {
            const index = ++reads;
            if (index === 1 && delayed === "status") await barrier;
            return { ...status, active_model: index === 1 ? "older" : "newer" };
          },
        },
      }),
    );
    const view = open(BenchmarksPage);
    try {
      await view.settle();
      if (delayed === "unmount") view.close();
      else if (delayed === "selection") chatState.setCheckpoint("newer");
      else {
        tick();
        await view.settle();
        assert.equal(chatState.params.checkpoint, "newer");
      }
      resolve();
      await new Promise((done) => setImmediate(done));
      assert.equal(chatState.params.checkpoint, delayed === "unmount" ? MODEL : "newer");
    } finally {
      view.close();
      chatState.hydratePersistedSettings = original;
    }
  });
}

test("Apply retries a transient post-load status failure for the right slot without reloading", async () => {
  const target = "unsloth/other-GGUF";
  const slots: string[] = [];
  let loaded = "";
  let count = 0;
  const { applyVariantToChat } = loadWithStubs<typeof import("../src/features/benchmarks/api/apply-to-chat.ts")>(
    api("apply-to-chat"),
    {
      "@/features/chat": {
        ...chat,
        loadModel: async (body: Body) => {
          loaded = String(body.model_path);
          count++;
        },
        getInferenceStatus: async (_: unknown, model: string) => {
          slots.push(model);
          if (slots.length === 1) throw new Error("status unavailable");
          return { ...status, active_model: loaded };
        },
      },
      "../lib/benchmark-account": benchmarkAccount,
      "../lib/bench-math": math,
      "./chat-base": chatBase,
    },
  );
  await applyVariantToChat({ label: "4K", load: { max_seq_length: 4096 } }, target, "Q4_K_M");
  assert.equal(count, 1);
  assert.equal(loaded, target);
  assert.deepEqual(slots, [target + ":Q4_K_M", target + ":Q4_K_M"]);
  assert.equal(chatState.params.checkpoint, target);
});
