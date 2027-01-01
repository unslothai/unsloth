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
const { pickIsLoaded, residentModelMatchesPick } = await import(
  "../src/features/chat/lib/resident-model-match.ts"
);
const { servedCheckpoint } = await import("../src/features/hub/lib/model-identity.ts");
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
const keepsFrom = runtimeHook.indexOf("const { keepModelsLoaded, loadedModels: loadedNow, params: paramsNow } =");
const keepsTo = runtimeHook.indexOf("try {", keepsFrom);
assert.ok(keepsFrom !== -1 && keepsTo > keepsFrom, "the keep-or-replace block moved; follow it here");
// The preflight and the decision behind it, as one run: what does this pick do to the loaded models?
const keepBlock = stripTypeScriptTypes(
  `const run = async () => {${runtimeHook.slice(from, to)}${runtimeHook.slice(keepsFrom, keepsTo)}return { keepsOthers, touchesOnlySelected, switchingNote };};`,
);
const accessFrom = runtimeHook.indexOf("const fileAccessByLoad =");
const accessTo = runtimeHook.indexOf("type PendingReplacementRollback", accessFrom);
assert.ok(accessFrom !== -1 && accessTo > accessFrom, "the file access map moved; follow it here");
const newFileAccess = new Function(
  `${stripTypeScriptTypes(runtimeHook.slice(accessFrom, accessTo))}return { fileAccessByLoad, rememberFileAccess, NO_FILE_ACCESS };`,
);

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
  fileAccessByLoad?: Map<string, unknown>;
};

async function select(t: TestContext, options: Options = {}) {
  const { adoptOnly = true, status, reloadHint = false, config } = options;
  const selected = options.selected ?? { id: OTHER, quant: QUANT };
  const { opened = MODEL, fileToken = "picked-file", fileAccessByLoad = new Map() } = options;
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
    activeNativePathToken: fileToken,
    activeNativePathExpiresAtMs: fileToken ? 1 : null,
  });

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
    fileAccessByLoad,
    NO_FILE_ACCESS: newFileAccess().NO_FILE_ACCESS,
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
  const { fileAccessByLoad, rememberFileAccess } = newFileAccess();
  rememberFileAccess("load-1", "first-file", 4_000_000_000_000);
  rememberFileAccess("load-2", "second-file", null);
  rememberFileAccess(null, "no-load", 1);
  rememberFileAccess("load-3", null, 1);
  assert.equal(fileAccessByLoad.size, 2);
  for (const adoptOnly of [true, false]) {
    const open = async (opened: string, native_load_id: string | null) => {
      const status = { native_load_id, active_model: native_load_id ? "my-model.gguf" : opened };
      const back = await select(t, { adoptOnly, fileAccessByLoad, opened, status, fileToken: null });
      return [back.fileToken, back.expires];
    };
    assert.deepEqual(await open("my-model.gguf", "load-1"), ["first-file", 4_000_000_000_000]);
    assert.deepEqual(await open("my-model.gguf", "load-2"), ["second-file", null]);
    assert.deepEqual(await open("load-2", "load-2"), ["second-file", null]);
    assert.deepEqual(await open("load-1", "load-2"), [null, null]);
    assert.deepEqual(await open("my-model.gguf", "load-3"), [null, null]);
    assert.deepEqual(await open(MODEL, null), [null, null]);
  }
});

test("a load this window did not start keeps the file of the model already selected", async (t) => {
  const selected = { id: MODEL, quant: QUANT };
  for (const adoptOnly of [true, false]) {
    const same = await select(t, { adoptOnly, selected, status: { native_load_id: "elsewhere" } });
    assert.equal(same.fileToken, "picked-file");
    const other = await select(t, { adoptOnly, status: { native_load_id: "elsewhere" } });
    assert.equal(other.fileToken, null);
  }
});

test("a load and a rollback both remember the dropped file under the new load", () => {
  assert.match(runtimeHook, /rememberFileAccess\(\s*loadResponse\.native_load_id,\s*nativePathToken,/);
  assert.match(runtimeHook, /rememberFileAccess\(\s*rollbackResponse\.native_load_id,\s*previousActiveNativePathToken,/);
});

test("a status refresh keeps a selected native slot distinct from its namesake", async () => {
  const { resolveInferenceCheckpointId } = await import(srcUrl("lib/apply-inference-status-to-store.ts"));
  const status = { ...RUNNING, active_model: "my-model (2).gguf", native_load_id: "load-2" };
  for (const serving_checkpoints of [[status.active_model, "my-model.gguf"], [status.active_model]]) {
    assert.equal(resolveInferenceCheckpointId({ ...status, serving_checkpoints }), status.active_model);
  }
});

type Resident = { id: string; quant?: string | null; checkpoint?: string };
type KeepCase = {
  pick: { id: string; quant?: string; path?: string; token?: string };
  loaded: Resident[];
  forceReload?: boolean;
  keep?: boolean;
  status?: "none" | Record<string, unknown>;
  selectedToken?: string;
};

async function keeps({ pick, loaded, forceReload = true, keep = true, status, selectedToken }: KeepCase) {
  const primary = loaded[0];
  const live = {
    params: { checkpoint: primary?.checkpoint ?? primary?.id ?? null, engine: "auto" },
    activeGgufVariant: primary?.quant ?? null,
    activeNativePathToken: selectedToken ?? null,
    keepModelsLoaded: keep,
    loadedModels: loaded,
  };
  const scope = {
    adoptOnly: false,
    modelId: pick.id,
    loadPath: pick.path ?? pick.id,
    ggufVariant: pick.quant,
    forceReload,
    nativePathToken: pick.token ?? null,
    keepSpeculative: false,
    selectedCheckpoint: live.params.checkpoint,
    pendingConfig: DEFAULT_PER_MODEL_CONFIG,
    DEFAULT_PER_MODEL_CONFIG,
    useChatRuntimeStore: { getState: () => live },
    usePlatformStore: { getState: () => ({}) },
    servedCheckpoint,
    // As the server answers: about the named model when it is loaded, else about the active one.
    getInferenceStatus: async (_signal: unknown, model: string) => {
      if (status === "none") throw new Error("offline");
      const named = loaded.find((m) => (m.checkpoint ?? m.id) === model) ?? primary;
      return { active_model: named?.id ?? null, gguf_variant: named?.quant ?? null, loading: [], ...status };
    },
    ensureGpuDeviceCache: async () => {},
    loadManagedLlamaFlags: async () => null,
    loadPathForEngine: (_engine: unknown, _id: string, path: string) => path,
    residentModelMatchesPick,
    pickIsLoaded,
    residentRuntimeMatchesConfig: () => false,
    residentSpeculativeNeedsRepair: () => false,
    takesOnlyNewReasoningBudget: () => false,
    normalizeSpeculativeType: () => "auto",
    readPersistedSpeculativeType: () => "auto",
    currentRuntimePerModelConfig: () => DEFAULT_PER_MODEL_CONFIG,
    readServerWideReloadHints: async () => false,
    isExternalModelId: () => false,
  };
  return new Function(...Object.keys(scope), `${keepBlock}\nreturn run();`)(...Object.values(scope)) as Promise<{
    keepsOthers: boolean;
    touchesOnlySelected: boolean;
    switchingNote: string;
  }>;
}

const CHAT = { id: "unsloth/gemma-4-E4B-it-GGUF", quant: "UD-Q4_K_XL" };
const EMBEDDING = { id: "unsloth/embeddinggemma-2-GGUF", quant: "UD-Q4_K_XL" };

test("Load in Run settings keeps the loaded models when the model is not loaded yet (#22358)", async () => {
  for (const pick of [
    EMBEDDING,
    { id: "gpustack/bge-reranker-v2-m3-GGUF", quant: "Q4_0" },
    { id: "unsloth/orpheus-3b-0.1-ft-GGUF", quant: "Q4_K_M" },
    { id: "unsloth/Qwen3-8B" },
    { ...CHAT, quant: "Q8_0" },
    { ...EMBEDDING, path: "/hub/models--unsloth--embeddinggemma-2-GGUF/snapshots/abc" },
    { id: "my-model.gguf", token: "dropped-file" },
  ]) {
    for (const loaded of [[CHAT], [CHAT, { id: "unsloth/Qwen3-4B-GGUF", quant: "Q4_K_M" }]]) {
      for (const forceReload of [true, false]) {
        const found = await keeps({ pick, loaded, forceReload });
        assert.deepEqual(
          [found.keepsOthers, found.touchesOnlySelected, found.switchingNote],
          [true, false, "Keeping the loaded models."],
          JSON.stringify({ pick, forceReload, loaded: loaded.length }),
        );
      }
    }
  }
});

test("new settings for a loaded model still replace that model", async () => {
  const path = "/hub/models--unsloth--gemma-4-E4B-it-GGUF/snapshots/abc";
  const one = { keepsOthers: false, touchesOnlySelected: false, switchingNote: "Switching models." };
  assert.deepEqual(await keeps({ pick: CHAT, loaded: [CHAT] }), one);
  // Loaded by its id, picked by its folder; loaded by its folder, picked by its id.
  assert.deepEqual(await keeps({ pick: { ...CHAT, path }, loaded: [CHAT] }), one);
  assert.deepEqual(await keeps({ pick: { ...CHAT, path }, loaded: [{ ...CHAT, checkpoint: path }] }), one);
  // Its quant is still being read.
  assert.deepEqual(await keeps({ pick: CHAT, loaded: [{ id: CHAT.id }], status: { active_model: null } }), one);
  // A file dropped again, and Reload of the file that runs.
  const file = { id: "my-model.gguf", quant: null };
  assert.deepEqual(await keeps({ pick: { id: file.id, token: "new" }, loaded: [file] }), one);
  assert.deepEqual(await keeps({ pick: { id: file.id, token: "t" }, loaded: [file], selectedToken: "t" }), one);
  const both = await keeps({ pick: EMBEDDING, loaded: [CHAT, EMBEDDING] });
  assert.deepEqual([both.keepsOthers, both.touchesOnlySelected], [false, true]);
});

test("without an answer from the server, or with the setting off, a load replaces as before", async () => {
  assert.equal((await keeps({ pick: EMBEDDING, loaded: [CHAT], status: "none" })).keepsOthers, false);
  assert.equal((await keeps({ pick: EMBEDDING, loaded: [CHAT], keep: false })).keepsOthers, false);
});
