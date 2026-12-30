// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp, deepMerge } = await import(
  "./helpers/store-stubs/settings-http.ts"
);
const { useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const {
  loadedContextForParams,
  mergeBackendRecommendedInference,
  recommendedValuesForPick,
  replayMaxTokensCap,
} = await import("../src/features/chat/presets/preset-policy.ts");
const { resolveQwenThinkingParams } = await import(
  "../src/features/chat/utils/qwen-sampling-table.ts"
);
const { loadedContextFields } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { engineParamsFrom, reasoningCapsFromLoad } = await import(
  "../src/features/chat/lib/apply-inference-status-to-store.ts"
);
const { useCompareReasoningStore, withComparePaneReasoning } = await import(
  "../src/features/chat/stores/compare-reasoning-store.ts"
);
const { withComparePaneQwenSampling } = await import("../src/features/chat/utils/qwen-params.ts");

const QWEN = "unsloth/Qwen3-0.6B-GGUF";
const GEMMA = "unsloth/gemma-3-270m-it-GGUF";
const QWEN35 = "unsloth/Qwen3.5-27B-GGUF";
const CONTEXT = 32768;
const REQUESTED_CONTEXT = 4096;
const RECOMMENDED: Record<string, { temperature: number; top_p: number; top_k: number }> = {
  [QWEN]: { temperature: 0.6, top_p: 0.95, top_k: 20 },
  [GEMMA]: { temperature: 1, top_p: 0.95, top_k: 64 },
  [QWEN35]: { temperature: 0.7, top_p: 0.8, top_k: 20 },
};

const composer = readSrc("features/chat/shared-composer.tsx");
const loadAt = composer.indexOf("const resp = await loadModel(");
const start = composer.indexOf("upgradeUnloadedActive = false;", loadAt);
const end = composer.indexOf("store.setModelRequiresTrustRemoteCode(", start);
assert.ok(loadAt >= 0 && start > loadAt && end > start);
const commitPaneLoad = new Function(
  "useChatRuntimeStore",
  "resp",
  "sel",
  "targetIsGguf",
  "effectiveMaxSeqLength",
  "engineParamsFrom",
  "loadedContextFields",
  "replayMaxTokensCap",
  "mergeBackendRecommendedInference",
  "loadedContextForParams",
  "resolveQwenThinkingParams",
  "recommendedValuesForPick",
  "withComparePaneReasoning",
  "reasoningCapsFromLoad",
  "pane",
  "draftId",
  "paneEngineFields",
  `let upgradeUnloadedActive; ${composer.slice(start, end)}`,
);

function response(model: string, gguf = true) {
  return {
    status: "loaded",
    model,
    supports_reasoning: model === QWEN35,
    is_gguf: gguf,
    context_length: CONTEXT,
    inference: RECOMMENDED[model],
  };
}

function pickerLoad(model: string): void {
  const store = useChatRuntimeStore.getState();
  store.setParams(
    mergeBackendRecommendedInference({
      current: store.params,
      response: response(model),
      modelId: model,
      presetSource: store.activePresetSource,
      presetEditedKeys: store.presetEditedKeys,
      loadedContextLength: CONTEXT,
    }),
    { fromModelDefaults: true, maxTokensCap: CONTEXT },
  );
  store.setCheckpoint(model, "Q4_K_M");
}

function compareLoad(model: string, gguf = true, variant = "Q4_K_M", loaded: object = response(model, gguf)): void {
  commitPaneLoad(
    useChatRuntimeStore,
    loaded,
    { id: model, ggufVariant: gguf ? variant : null },
    gguf,
    gguf ? 0 : REQUESTED_CONTEXT,
    engineParamsFrom,
    loadedContextFields,
    replayMaxTokensCap,
    mergeBackendRecommendedInference,
    loadedContextForParams,
    resolveQwenThinkingParams,
    recommendedValuesForPick,
    withComparePaneReasoning,
    reasoningCapsFromLoad,
    "model1",
    "pair",
    { load_in_4bit: true },
  );
}

function sampling() {
  const { temperature, topP, topK } = useChatRuntimeStore.getState().params;
  return { temperature, topP, topK };
}

function stored(): Record<string, Record<string, unknown>> {
  const settings = settingsHttp.puts.reduce(
    (merged, put) => deepMerge(merged, put),
    settingsHttp.settings,
  );
  return (settings.inferenceParamsByModel ?? {}) as Record<string, Record<string, unknown>>;
}

async function settled(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 600));
}

test.before(async () => {
  settingsHttp.settings = {};
  await useChatRuntimeStore.getState().hydratePersistedSettings();
  assert.equal(useChatRuntimeStore.getState().rememberParamsPerModel, true);
  assert.equal(useChatRuntimeStore.getState().activePresetSource, "builtin-default");
});

test.beforeEach(() => {
  useChatRuntimeStore.getState().clearCheckpoint();
  useChatRuntimeStore.setState({ paramsByModel: {} });
  settingsHttp.settings = {};
  settingsHttp.puts = [];
});

test("a compare pane model runs with its own recommended sampling", async () => {
  pickerLoad(QWEN);
  assert.deepEqual(sampling(), { temperature: 0.6, topP: 0.95, topK: 20 });

  compareLoad(GEMMA);
  assert.deepEqual(sampling(), { temperature: 1, topP: 0.95, topK: 64 });
  assert.equal(useChatRuntimeStore.getState().activeGgufVariant, "Q4_K_M");

  compareLoad(QWEN);
  assert.deepEqual(sampling(), { temperature: 0.6, topP: 0.95, topK: 20 });

  const byModel = useChatRuntimeStore.getState().paramsByModel;
  assert.equal(byModel[GEMMA]?.temperature, 1);
  assert.equal(byModel[GEMMA]?.topK, 64);
  await settled();
  assert.equal(stored()[GEMMA]?.temperature, 1);
  assert.equal(stored()[GEMMA]?.topK, 64);

  pickerLoad(GEMMA);
  assert.deepEqual(sampling(), { temperature: 1, topP: 0.95, topK: 64 });
});

test("a compare pane model keeps its remembered sampling over the recommendation", () => {
  useChatRuntimeStore.setState({
    paramsByModel: { [GEMMA]: { temperature: 0.4, topK: 30 } },
  });
  pickerLoad(QWEN);
  compareLoad(GEMMA);
  assert.equal(sampling().temperature, 0.4);
  assert.equal(sampling().topK, 30);
  compareLoad(QWEN);
  assert.deepEqual(sampling(), { temperature: 0.6, topP: 0.95, topK: 20 });
  assert.equal(useChatRuntimeStore.getState().paramsByModel[GEMMA]?.temperature, 0.4);
});

test("an edited Default holds only the moved keys on a compare pane load", (t) => {
  const store = useChatRuntimeStore.getState();
  t.after(() => store.setActivePresetSource("builtin-default"));
  pickerLoad(QWEN);
  store.setActivePresetSource("modified");
  compareLoad(GEMMA);
  assert.deepEqual(sampling(), { temperature: 1, topP: 0.95, topK: 64 });

  store.setActivePresetSource("modified", "temperature");
  store.setParams({ ...useChatRuntimeStore.getState().params, temperature: 0.3 });
  useChatRuntimeStore.setState({ paramsByModel: {} });
  compareLoad(QWEN);
  assert.deepEqual(sampling(), { temperature: 0.3, topP: 0.95, topK: 20 });
});

test("a non-GGUF compare pane load takes its sampling and context without filing an entry", async () => {
  pickerLoad(QWEN);
  compareLoad(GEMMA, false);
  assert.deepEqual(sampling(), { temperature: 1, topP: 0.95, topK: 64 });
  assert.equal(useChatRuntimeStore.getState().params.maxSeqLength, REQUESTED_CONTEXT);
  assert.equal(useChatRuntimeStore.getState().paramsByModel[GEMMA], undefined);

  compareLoad(QWEN, false);
  assert.deepEqual(sampling(), { temperature: 0.6, topP: 0.95, topK: 20 });
  await settled();
  assert.equal(stored()[GEMMA]?.temperature, 1);
  assert.equal(stored()[GEMMA]?.topK, 64);
});

test("a compare pane Qwen model gets the sampling for the active thinking mode", () => {
  pickerLoad(GEMMA);
  useChatRuntimeStore.setState({ reasoningEnabled: true });
  compareLoad(QWEN35);
  assert.deepEqual(sampling(), { temperature: 1, topP: 0.95, topK: 20 });

  compareLoad(GEMMA);
  useChatRuntimeStore.setState({ reasoningEnabled: false });
  useChatRuntimeStore.setState({ paramsByModel: {} });
  compareLoad(QWEN35);
  assert.deepEqual(sampling(), { temperature: 0.7, topP: 0.8, topK: 20 });

  compareLoad(GEMMA);
  useChatRuntimeStore.setState({ paramsByModel: {} });
  useCompareReasoningStore.getState().setChoice("pair", "model1", { enabled: true });
  compareLoad(QWEN35);
  assert.deepEqual(sampling(), { temperature: 1, topP: 0.95, topK: 20 });
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
});

test("a compare pane keeps the requested quant and samples for the loaded Qwen4 quant", () => {
  const model = "unsloth/Qwen4-35B-A3B-GGUF";
  useChatRuntimeStore.setState({ reasoningEnabled: true });
  for (const [requested, loaded] of [["UD-Q4_K_XL", "UD-IQ1_S"], ["UD-IQ1_S", undefined]] as const) {
    compareLoad(model, true, requested, {
      ...response(model), supports_reasoning: true, gguf_variant: loaded,
      inference: { temperature: 1, min_p: 0.01, presence_penalty: 1.5 },
    });
    const { activeGgufVariant, params } = useChatRuntimeStore.getState();
    assert.deepEqual([activeGgufVariant, params.minP, params.presencePenalty], [requested, 0.01, 1.5]);
  }
});

test("an NPU load keeps its sized window when Lemonade reports no model limit", () => {
  const fields = loadedContextFields({
    is_npu: true,
    context_length: 65536,
    max_context_length: 65536,
    native_context_length: null,
  });
  assert.equal(fields.loadedContextLength, 65536);
  assert.equal(fields.maxContextLength, 65536);
  assert.equal(fields.loadedNpuContextFit, null);
  const fallback = loadedContextFields({ is_npu: true, context_length: 8192, npu_context_fit: 0 });
  assert.equal(fallback.loadedNpuContextFit, 0);
  assert.equal(fallback.loadedContextLength, 8192);
});

test("a compare pane's request runs Qwen's sampling for its own thinking mode", () => {
  const model = "unsloth/Qwen3.5-27B-GGUF";
  const base = {
    params: { checkpoint: model, temperature: 1, topP: 1, topK: 1 },
    supportsReasoning: true,
    reasoningAlwaysOn: false,
    activePresetSource: "builtin-default",
    presetEditedKeys: [],
  } as never as Parameters<typeof withComparePaneQwenSampling>[0];
  const sampled = (enabled: boolean, pane: unknown, over = {}) => {
    const { temperature, topP, topK } = withComparePaneQwenSampling(
      { ...base, reasoningEnabled: enabled, ...over },
      pane,
    ).params;
    return { temperature, topP, topK };
  };
  const on = resolveQwenThinkingParams(model.toLowerCase(), true);
  const off = resolveQwenThinkingParams(model.toLowerCase(), false);
  assert.notDeepEqual(on, off);
  assert.deepEqual(sampled(true, "model1"), { temperature: on?.temperature, topP: on?.topP, topK: on?.topK });
  assert.deepEqual(sampled(false, "lora"), { temperature: off?.temperature, topP: off?.topP, topK: off?.topK });
  assert.deepEqual(sampled(true, undefined), { temperature: 1, topP: 1, topK: 1 });
  assert.deepEqual(sampled(true, "model1", { activePresetSource: "custom" }), { temperature: 1, topP: 1, topK: 1 });
  assert.deepEqual(
    sampled(true, "model1", {
      supportsReasoning: false,
      params: { checkpoint: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", temperature: 0.7, topP: 0.8, topK: 20 },
    }),
    { temperature: 0.7, topP: 0.8, topK: 20 },
  );
  const q4 = (on: boolean) => withComparePaneQwenSampling({ ...base, params: { checkpoint: "unsloth/Qwen4-35B-A3B-GGUF" }, activeGgufVariant: "UD-IQ1_S", reasoningEnabled: on } as typeof base, "model1").params;
  for (const on of [true, false]) assert.deepEqual([q4(on).minP, q4(on).presencePenalty], [0.01, 1.5]);
});

test("a pane set to Off loads Qwen with non-thinking sampling after an always-thinking model", () => {
  compareLoad(GEMMA);
  useChatRuntimeStore.setState({
    paramsByModel: {},
    supportsReasoning: true,
    reasoningAlwaysOn: false,
    supportsReasoningOff: false,
    reasoningStyle: "reasoning_effort",
  });
  useCompareReasoningStore.getState().setChoice("pair", "model1", { enabled: false });
  compareLoad(QWEN35);
  assert.deepEqual(sampling(), { temperature: 0.7, topP: 0.8, topK: 20 });
  useCompareReasoningStore.setState({ byPair: {}, capsByPane: {} });
});
