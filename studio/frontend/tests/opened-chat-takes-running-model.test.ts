// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register, stripTypeScriptTypes } from "node:module";
import test, { type TestContext } from "node:test";

import type * as applyStatus from "../src/features/chat/lib/apply-inference-status-to-store.ts";
import type * as chatRuntime from "../src/features/chat/stores/chat-runtime-store.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { store: storage } = installLocalStorageFake();
register("./thread-sampling-resolver.mjs", import.meta.url);
const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const { residentRuntimeMatchesConfig, residentSpeculativeNeedsRepair } = await import(
  "../src/features/chat/lib/resident-config-match.ts"
);
const { residentModelMatchesPick } = await import(
  "../src/features/chat/lib/resident-model-match.ts"
);
const { DEFAULT_PER_MODEL_CONFIG, resolveInitialConfig } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);

const srcUrl = (path: string) => new URL(`../src/features/chat/${path}`, import.meta.url).href;
const MODEL = "unsloth/Qwen3-8B-GGUF";
const OTHER = "unsloth/gemma-4-E2B-it-GGUF";
const QUANT = "Q4_K_M";
const RUNNING = {
  active_model: MODEL,
  gguf_variant: QUANT,
  is_gguf: true,
  requested_context_length: 0,
  speculative_type: "auto",
  loading: [],
  supports_reasoning: true,
  reasoning_style: "enable_thinking_effort",
  reasoning_effort_levels: ["low", "medium", "high"],
  reasoning_effort_default: "high",
};

const runtimeHook = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
const from = runtimeHook.indexOf(
  "if (!forceReload && !nativePathToken) {\n        // A quant loaded beside",
);
const to = runtimeHook.indexOf("if (adoptOnly) {\n        if (modelSelectionIntentEpoch", from);
assert.ok(from !== -1 && to !== -1, "the adopt block moved; follow it here");
const adoptBlock = stripTypeScriptTypes(`const run = async () => {${runtimeHook.slice(from, to)}};`);

type Options = {
  adoptOnly?: boolean;
  status?: Record<string, unknown>;
  reloadHint?: boolean;
  config?: Record<string, unknown>;
  chat?: Record<string, unknown> | null;
  modelThinking?: boolean;
  selected?: { id: string; quant: string };
  otherModelThinking?: boolean;
  created?: boolean;
  saveFirst?: boolean;
  held?: boolean;
  /** Runs while the switch waits for the model's status. */
  whileWaiting?: (chat: ChatRuntime) => void | Promise<void>;
};
type ChatRuntime = typeof chatRuntime;

/** Runs selectModel's adopt block on the real store and status handler. */
async function select(t: TestContext, options: Options = {}) {
  const { adoptOnly = true, status, reloadHint = false, config, chat = null } = options;
  let { whileWaiting } = options;
  const selected = options.selected ?? { id: OTHER, quant: QUANT };
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  if (options.modelThinking !== undefined) {
    storage.set(`unsloth_model_reasoning_enabled::${MODEL}`, String(options.modelThinking));
  }
  if (options.otherModelThinking !== undefined) {
    storage.set("unsloth_chat_reasoning_enabled", String(options.otherModelThinking));
    storage.set(`unsloth_model_reasoning_enabled::${OTHER}`, String(options.otherModelThinking));
  }
  settingsHttp.settings = { rememberParamsPerModel: false };
  threadRows.reset();
  const scenario = `?scenario=${encodeURIComponent(t.name)}-${Math.random()}`;
  const runtime = (await import(
    srcUrl("stores/chat-runtime-store.ts") + scenario
  )) as typeof chatRuntime;
  const { applyActiveModelStatusToStore } = (await import(
    srcUrl("lib/apply-inference-status-to-store.ts") + scenario
  )) as typeof applyStatus;
  const store = runtime.useChatRuntimeStore;
  await store.getState().hydratePersistedSettings();
  store.getState().setCheckpoint(selected.id, selected.quant);
  if (options.otherModelThinking !== undefined) {
    store.setState({ reasoningEnabled: options.otherModelThinking, reasoningEffort: "low" });
  }
  const applyChat = () => {
    const onOtherModel = store.getState().params.checkpoint !== MODEL;
    store.getState().applyThreadScopedSettings("chat", chat, { onOtherModel });
  };
  store.getState().setActiveThreadId("chat", { fromDraft: options.created });
  if (options.held) runtime.beginThreadScopedPairing("chat");
  else applyChat();
  if (options.saveFirst) await runtime.awaitThreadScopedSettingsWrite("chat");
  store.setState({ activeNativePathToken: "picked-file", activeNativePathExpiresAtMs: 1 });

  const scope = {
    adoptOnly,
    modelId: MODEL,
    loadPath: MODEL,
    ggufVariant: QUANT,
    forceReload: false,
    nativePathToken: null,
    keepSpeculative: false,
    pickedInChat: true,
    selectedCheckpoint: selected.id,
    pendingConfig: config && { ...DEFAULT_PER_MODEL_CONFIG, ...config },
    modelSelectionIntentEpoch: 1,
    loadIntentId: 1,
    pendingReplacementRollback: null,
    DEFAULT_PER_MODEL_CONFIG,
    GPU_LAYERS_AUTO: -1,
    DEFAULT_MAX_SEQ_LENGTH: 4096,
    defaultInferenceParams: { maxSeqLength: 4096 },
    useChatRuntimeStore: store,
    usePlatformStore: { getState: () => ({}) },
    servedCheckpoint: () => MODEL,
    getInferenceStatus: async () => {
      const act = whileWaiting;
      whileWaiting = undefined;
      await act?.(runtime);
      return { ...RUNNING, ...status };
    },
    ensureGpuDeviceCache: async () => {},
    loadManagedLlamaFlags: async () => null,
    loadPathForEngine: (_engine: unknown, _id: string, path: string) => path,
    residentModelMatchesPick,
    residentRuntimeMatchesConfig,
    residentSpeculativeNeedsRepair,
    normalizeSpeculativeType: runtime.normalizeSpeculativeType,
    readPersistedSpeculativeType: () => "auto",
    readPersistedGpuMemoryMode: () => "auto",
    isGgufEngine: () => false,
    isServedByMlx: () => false,
    ggufOnManagedEngine: () => false,
    defaultEngineGpuIds: () => [0],
    normalizeMaxSeqLength: (value: number | null | undefined) => value ?? null,
    resolveInitialConfig,
    currentRuntimePerModelConfig: () => DEFAULT_PER_MODEL_CONFIG,
    resolveLoadMaxSeqLength: (load: { customContextLength: number | null }) =>
      load.customContextLength ?? 0,
    reconcilePersistedGpuIds: (ids: number[] | null) => ids,
    sameGpuSelection: () => false,
    readServerWideReloadHints: async () => reloadHint,
    rivalLoadStarted: () => false,
    loadInFlight: () => false,
    stillWanted: () => true,
    restorePreviousConfig: () => {},
    applyActiveModelStatusToStore,
    syncModelCapabilities: () => {},
    refreshContextUsage: () => {},
  };
  await new Function(...Object.keys(scope), `${adoptBlock}\nreturn run();`)(
    ...Object.values(scope),
  );
  if (options.held) applyChat();
  const state = store.getState();
  await runtime.awaitThreadScopedSettingsWrite("chat");
  await runtime.flushPendingChatSettings();
  await runtime.awaitStartedThreadScopedSettingsWrites();
  return {
    runtime,
    adopted: state.params.checkpoint === MODEL,
    thinking: state.reasoningEnabled,
    effort: state.reasoningEffort,
    gpus: state.selectedGpuIds,
    fileToken: state.activeNativePathToken,
    saved: { ...chat, ...threadRows.rows.get("chat") } as Record<string, unknown>,
  };
}

test("opening a chat takes its running model whatever settings it was loaded with", async (t) => {
  const otherSettings = { requested_context_length: 8192 };
  assert.equal((await select(t)).adopted, true);
  assert.equal((await select(t, { status: otherSettings })).adopted, true);
  assert.equal((await select(t, { reloadHint: true })).adopted, true);
  // A pick still loads its own settings.
  assert.equal((await select(t, { adoptOnly: false })).adopted, true);
  assert.equal((await select(t, { adoptOnly: false, status: otherSettings })).adopted, false);
  assert.equal((await select(t, { adoptOnly: false, reloadHint: true })).adopted, false);
});

test("opening a chat takes only its own model, once it is ready", async (t) => {
  for (const status of [
    { active_model: "unsloth/other-GGUF" },
    { gguf_variant: "Q8_0" },
    { loading: [MODEL] },
    { audio_probe_pending: true },
  ]) {
    assert.equal((await select(t, { status })).adopted, false, JSON.stringify(status));
  }
});

test("a saved GPU pick is shown only when the running model uses it", async (t) => {
  const config = { selectedGpuIds: [1] };
  const used = await select(t, { config, status: { requested_gpu_ids: [1] } });
  assert.deepEqual([used.adopted, used.gpus], [true, [1]]);
  const unused = await select(t, { config, status: { requested_gpu_ids: [0] } });
  assert.equal(unused.adopted, true);
  assert.notDeepEqual(unused.gpus, [1]);
});

test("a model that is already running does not inherit the previous model's file", async (t) => {
  for (const adoptOnly of [true, false]) {
    assert.equal((await select(t, { adoptOnly })).fileToken, null);
    const otherQuant = { id: MODEL, quant: "Q8_0" };
    assert.equal((await select(t, { adoptOnly, selected: otherQuant })).fileToken, null);
    const sameModel = { id: MODEL, quant: QUANT };
    assert.equal((await select(t, { adoptOnly, selected: sameModel })).fileToken, "picked-file");
  }
});

test("opening a chat keeps the thinking and effort saved in it", async (t) => {
  const chat = { reasoningEnabled: false, reasoningEffort: "medium" };
  for (const modelThinking of [undefined, true]) {
    const opened = await select(t, { chat, modelThinking });
    assert.deepEqual([opened.thinking, opened.effort], [false, "medium"]);
  }
  // Without its own, the chat follows the model.
  const inherits = await select(t, { chat: { temperature: 0.5 }, modelThinking: false });
  assert.deepEqual([inherits.thinking, inherits.effort], [false, "high"]);
  // A pick starts at the model's settings.
  const picked = await select(t, { adoptOnly: false, chat });
  assert.deepEqual([picked.thinking, picked.effort], [true, "high"]);
});

test("a thinking or effort change made during the switch is kept and saved", async (t) => {
  const chat = { reasoningEnabled: false, reasoningEffort: "medium" };
  const change = ({ useChatRuntimeStore }: ChatRuntime) => {
    useChatRuntimeStore.getState().setReasoningEnabled(true);
    useChatRuntimeStore.getState().setReasoningEffort("low");
  };
  const changeAndSave = async (runtime: ChatRuntime) => {
    change(runtime);
    await runtime.awaitThreadScopedSettingsWrite("chat");
  };
  for (const saved of [chat, null]) {
    for (const [name, options] of Object.entries({
      pending: { whileWaiting: change },
      saved: { whileWaiting: changeAndSave },
      "before the chat's settings are read": { whileWaiting: change, held: true },
    })) {
      const opened = await select(t, { chat: saved, modelThinking: false, ...options });
      assert.deepEqual([opened.thinking, opened.effort], [true, "low"], name);
      assert.equal(opened.saved.reasoningEnabled, true, name);
      assert.equal(opened.saved.reasoningEffort, "low", name);
    }
  }
});

test("a chat without saved thinking follows its model each time it is opened", async (t) => {
  const setup = { modelThinking: false, otherModelThinking: true };
  const editTemperature = ({ useChatRuntimeStore }: ChatRuntime) => {
    const { params, setParams } = useChatRuntimeStore.getState();
    setParams({ ...params, temperature: 0.3 });
  };
  const saveTemperature = async (runtime: ChatRuntime) => {
    editTemperature(runtime);
    await runtime.awaitThreadScopedSettingsWrite("chat");
  };
  for (const [name, options] of Object.entries({
    "switched before the first save": {},
    "switched after the first save": { saveFirst: true },
    "switched before its settings were read": { held: true },
    "another setting still being saved": { whileWaiting: editTemperature },
    "another setting saved first": { whileWaiting: saveTemperature },
    "left before the model was loaded": { saveFirst: true, status: { active_model: OTHER } },
  })) {
    const first = await select(t, { ...setup, ...options });
    if (first.adopted) assert.deepEqual([first.thinking, first.effort], [false, "high"], name);
    const again = await select(t, { ...setup, chat: first.saved });
    assert.deepEqual([again.thinking, again.effort], [false, "high"], `${name}, reopened`);
  }
});

test("a chat that was just sent keeps the thinking it was sent with", async (t) => {
  const setup = { modelThinking: false, otherModelThinking: true };
  for (const saveFirst of [false, true]) {
    const sent = await select(t, { ...setup, created: true, saveFirst });
    assert.deepEqual([sent.thinking, sent.saved.reasoningEnabled], [true, true]);
  }
  const { runtime } = await select(t, { ...setup, created: true });
  const { applyThreadScopedSettings } = runtime.useChatRuntimeStore.getState();
  applyThreadScopedSettings("chat", null, { onOtherModel: false });
  assert.equal(runtime.useChatRuntimeStore.getState().reasoningEnabled, true);
});

test("a chat without saved thinking keeps its model's when its settings are applied again", async (t) => {
  const setup = { modelThinking: false, otherModelThinking: true };
  for (const again of ["refreshed from another tab", "left and reopened"]) {
    for (const neighbor of [{ reasoningEnabled: true, reasoningEffort: "medium" }, null]) {
      const { runtime } = await select(t, { ...setup, saveFirst: true });
      const state = () => runtime.useChatRuntimeStore.getState();
      const thinking = () => [state().reasoningEnabled, state().reasoningEffort];
      const apply = (id: string, options = {}) =>
        state().applyThreadScopedSettings(id, threadRows.rows.get(id) ?? null, {
          onOtherModel: false,
          ...options,
        });
      const open = async (id: string) => {
        state().setActiveThreadId(id);
        state().applyThreadScopedSettings(null, null);
        await runtime.awaitThreadScopedSettingsWrite(id);
        apply(id);
      };
      if (again === "left and reopened") {
        if (neighbor) threadRows.rows.set("neighbor", neighbor);
        await open("neighbor");
        assert.deepEqual(thinking(), neighbor ? [true, "medium"] : [false, "high"], "neighbor");
        await open("chat");
      } else {
        apply("chat", { fromRemote: true });
      }
      assert.deepEqual(thinking(), [false, "high"], again);
      state().setParams({ ...state().params, temperature: 0.37 });
      await runtime.awaitThreadScopedSettingsWrite("chat");
      const { temperature, reasoningEnabled, reasoningEffort } = threadRows.rows.get("chat") ?? {};
      assert.deepEqual([temperature, reasoningEnabled, reasoningEffort], [0.37, false, "high"], again);
    }
  }
});

test("a chat without saved thinking takes its model's when that model is already selected", async (t) => {
  const openNeighbor = ({ useChatRuntimeStore }: ChatRuntime) => {
    const { setActiveThreadId, applyThreadScopedSettings } = useChatRuntimeStore.getState();
    setActiveThreadId("neighbor");
    applyThreadScopedSettings(null, null);
    applyThreadScopedSettings("neighbor", null, { onOtherModel: false });
    return useChatRuntimeStore.getState().reasoningEnabled;
  };
  const chat = { reasoningEnabled: true, reasoningEffort: "medium" };
  const picked = await select(t, { chat, modelThinking: false, otherModelThinking: true });
  assert.equal(openNeighbor(picked.runtime), false, "the user's choice for the model");
  const loaded = await select(t, { otherModelThinking: false });
  loaded.runtime.useChatRuntimeStore.setState({ reasoningEnabled: true });
  loaded.runtime.noteLoadedModelReasoningMode(MODEL, true, true);
  assert.equal(openNeighbor(loaded.runtime), true, "the model's default from its load");
});
