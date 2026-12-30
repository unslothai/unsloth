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
const { residentRuntimeMatchesConfig, residentSpeculativeNeedsRepair, takesOnlyNewReasoningBudget } = await import(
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
};

const runtimeHook = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
const from = runtimeHook.indexOf("const reopensNativeFile =");
const to = runtimeHook.indexOf("if (adoptOnly) {\n        if (modelSelectionIntentEpoch", from);
assert.ok(from !== -1 && to !== -1, "the adopt block moved; follow it here");
const adoptBlock = stripTypeScriptTypes(`const run = async () => {${runtimeHook.slice(from, to)}return budgetOnly;};`);
const loadStart = runtimeHook.indexOf("await readLoadedStatus(");
const loadEnd = runtimeHook.indexOf("postLoadRefresh.needed =", loadStart);
assert.ok(loadStart !== -1 && loadEnd > loadStart);
const afterLoad = stripTypeScriptTypes(runtimeHook.slice(loadStart, loadEnd));

type Options = {
  adoptOnly?: boolean;
  forceReload?: boolean;
  status?: Record<string, unknown>;
  confirmed?: Record<string, unknown>;
  reloadHint?: boolean;
  config?: Record<string, unknown>;
  selected?: { id: string; quant: string };
  opened?: string;
  fileToken?: string | null;
  fileAccessByModel?: WeakMap<object, unknown>;
  loadedModels?: chatRuntime.LoadedModelSummary[];
};

async function select(t: TestContext, options: Options = {}) {
  const { adoptOnly = true, status, reloadHint = false, config } = options;
  const selected = options.selected ?? { id: OTHER, quant: QUANT };
  const { opened = MODEL, fileToken = "picked-file", fileAccessByModel = new WeakMap() } = options;
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { rememberParamsPerModel: false };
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
  store.setState({
    loadedModels: options.loadedModels ?? [],
    activeNativePathToken: fileToken,
    activeNativePathExpiresAtMs: fileToken ? 4_000_000_000_000 : null,
  });
  if (fileToken) {
    const load = {
      useChatRuntimeStore: store,
      fileAccessByModel,
      modelId: selected.id,
      nativePathToken: fileToken,
      nativePathExpiresAtMs: store.getState().activeNativePathExpiresAtMs,
      readLoadedStatus: runtime.readLoadedStatus,
      refresh: async () => {},
      abortCtrl: new AbortController(),
      pickedInChat: true,
    };
    await new Function(...Object.keys(load), `return (async () => {${afterLoad}})();`)(
      ...Object.values(load),
    );
  }

  let reads = 0;
  let flagReads = 0;
  const scope = {
    adoptOnly,
    modelId: opened,
    loadPath: opened,
    ggufVariant: QUANT,
    forceReload: options.forceReload ?? false,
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
    fileAccessByModel,
    servedCheckpoint: () => opened,
    getInferenceStatus: async () => ({
      ...RUNNING, active_model: opened, ...status, ...(reads++ ? options.confirmed : undefined),
    }),
    ensureGpuDeviceCache: async () => {},
    loadManagedLlamaFlags: async () => { flagReads++; return null; },
    loadPathForEngine: (_engine: unknown, _id: string, path: string) => path,
    residentModelMatchesPick,
    residentRuntimeMatchesConfig,
    residentSpeculativeNeedsRepair,
    takesOnlyNewReasoningBudget,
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
  const budgetOnly = await new Function(...Object.keys(scope), `${adoptBlock}\nreturn run();`)(
    ...Object.values(scope),
  );
  const state = store.getState();
  return {
    budgetOnly,
    adopted: state.params.checkpoint === opened,
    flagReads,
    gpus: state.selectedGpuIds,
    fileToken: state.activeNativePathToken,
    expires: state.activeNativePathExpiresAtMs,
  };
}

test("a forced reload can retune only the ready model with no other changes", async (t) => {
  const status = { reasoning_budget_without_reload: true };
  const reload = { forceReload: true, adoptOnly: false, config: { reasoningBudget: 32 }, status };
  assert.equal((await select(t, reload)).budgetOnly, "running");
  assert.equal((await select(t, { ...reload, reloadHint: true })).budgetOnly, null);
  for (const mismatch of [{ active_model: OTHER }, { loading: [MODEL] }, { requested_context_length: 8192 }]) {
    assert.equal((await select(t, { ...reload, status: { ...status, ...mismatch } })).budgetOnly, null);
  }
});

test("opening a chat takes its running model whatever settings it was loaded with", async (t) => {
  const otherSettings = { requested_context_length: 8192 };
  assert.equal((await select(t)).adopted, true);
  const opened = await select(t, { status: otherSettings });
  assert.equal(opened.adopted, true);
  assert.equal(opened.flagReads, 0);
  assert.equal((await select(t, { reloadHint: true })).adopted, true);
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
    assert.equal((await select(t, { confirmed: status })).adopted, false, JSON.stringify(status));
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

test("going back to a dropped file's chat keeps that file for Reload", async (t) => {
  for (const adoptOnly of [true, false]) {
    const file = { id: "my-model.gguf", quant: QUANT };
    const loadedModels = [file, { id: MODEL, quant: QUANT }];
    const fileAccessByModel = new WeakMap();
    const away = await select(t, { adoptOnly, loadedModels, fileAccessByModel, selected: file });
    assert.equal(away.fileToken, null);
    const back = {
      adoptOnly,
      fileAccessByModel,
      loadedModels,
      fileToken: null,
      selected: { id: MODEL, quant: QUANT },
    };
    const returned = await select(t, { ...back, opened: file.id });
    assert.equal(returned.fileToken, "picked-file");
    assert.equal(returned.expires, 4_000_000_000_000);
    assert.equal((await select(t, { ...back, opened: OTHER })).fileToken, null);
    loadedModels[0] = { ...file };
    assert.equal((await select(t, { ...back, opened: file.id })).fileToken, null, "replaced slot");
    loadedModels[0] = { ...file, quant: "Q8_0" };
    await select(t, { ...back, selected: loadedModels[0], fileToken: "different-file" });
    assert.equal((await select(t, { ...back, opened: file.id })).fileToken, null);
  }
});
