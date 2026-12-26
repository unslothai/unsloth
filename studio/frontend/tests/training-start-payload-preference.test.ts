// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";

registerBundlerResolver();
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { validateTrainingConfig } = await import(
  "../src/features/training/lib/validation.ts"
);
const { serializeConfigToYaml, parseYamlConfig } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { parseBackendTrainingMethod, toBackendTrainingType, isPreferenceSupported } =
  await import("../src/features/training/lib/training-methods.ts");
const { buildTrainingMethodPatch } = await import(
  "../src/features/training/stores/training-method-transition.ts"
);
const { TRAINING_METHOD_ORDER, TRAINING_METHOD_META } = await import(
  "../src/features/training/lib/training-method-meta.ts"
);
const { parseRlMetrics } = await import(
  "../src/features/training/lib/training-sse-stream.ts"
);
const { preferenceConfigFrom, preferenceRequestFrom, preferenceLossTypes } =
  await import("../src/features/training/lib/preference-config.ts");
const { runConfigDraftSelections } = await import(
  "../src/features/training/lib/run-config-draft.ts"
);
const { DEFAULT_PREFERENCE_CONFIG, LR_DEFAULT_PREFERENCE } = await import(
  "../src/config/training.ts"
);
const { en } = await import("../src/i18n/locales/en.ts");
const { isTrainingMethod, isAdapterMethod } = await import(
  "../src/types/training.ts"
);

function configFor(patch: Partial<TrainingConfigState>): TrainingConfigState {
  return {
    ...initialTrainingConfigState,
    modelType: "text",
    selectedModel: "unsloth/Qwen2.5-0.5B-Instruct",
    datasetSource: "huggingface",
    dataset: "trl-lib/ultrafeedback_binarized",
    datasetSplit: "train",
    trainingMethod: "preference",
    batchSize: 2,
    gradientAccumulation: 4,
    ...patch,
  };
}

const payloadFor = (patch: Partial<TrainingConfigState> = {}) =>
  buildTrainingStartPayload(configFor(patch), null);

test("preference is an adapter method card with its own strings", () => {
  assert.ok(TRAINING_METHOD_ORDER.includes("preference"));
  assert.equal(TRAINING_METHOD_ORDER.at(-1), "grpo");
  assert.equal(
    TRAINING_METHOD_META.preference.labelKey,
    "studio.methods.preference.label",
  );
  assert.equal(en.studio.methods.preference.label, "Preference (DPO / ORPO / KTO)");
  assert.equal(isTrainingMethod("preference"), true);
  assert.equal(isAdapterMethod("preference"), true);
  assert.equal(toBackendTrainingType("preference"), "LoRA/QLoRA");
});

test("a DPO run posts training_type DPO with the preference settings", () => {
  const payload = payloadFor();
  assert.equal(payload.training_type, "DPO");
  assert.equal(payload.use_lora, true);
  assert.equal(payload.grpo, undefined);
  assert.deepEqual(payload.preference, {
    prompt_column: null,
    chosen_column: null,
    rejected_column: null,
    system_prompt: null,
    beta: null,
    loss_type: null,
  });
});

test("ORPO and KTO post their own training types; KTO sends its columns and weights", () => {
  const orpo = payloadFor({
    preference: { ...DEFAULT_PREFERENCE_CONFIG, method: "orpo", beta: 0.2 },
  });
  assert.equal(orpo.training_type, "ORPO");
  assert.equal(orpo.preference?.beta, 0.2);
  assert.equal("desirable_weight" in (orpo.preference ?? {}), false);
  const kto = payloadFor({
    preference: {
      ...DEFAULT_PREFERENCE_CONFIG,
      method: "kto",
      completionColumn: " response ",
      labelColumn: "label",
      desirableWeight: 1.33,
      lossType: "apo_zero_unpaired",
    },
  });
  assert.equal(kto.training_type, "KTO");
  assert.deepEqual(kto.preference, {
    prompt_column: null,
    chosen_column: null,
    rejected_column: null,
    completion_column: "response",
    label_column: "label",
    desirable_weight: 1.33,
    undesirable_weight: null,
    system_prompt: null,
    beta: null,
    loss_type: "apo_zero_unpaired",
  });
});

test("a loss type of another method is never sent", () => {
  const payload = payloadFor({
    preference: { ...DEFAULT_PREFERENCE_CONFIG, method: "orpo", lossType: "ipo" },
  });
  assert.equal(payload.preference?.loss_type, null);
  assert.deepEqual(preferenceLossTypes("dpo"), ["sigmoid", "ipo", "hinge"]);
  assert.deepEqual(preferenceLossTypes("orpo"), []);
});

test("preference runs turn off evaluation, packing, completion masking and drafters, and keep offload", () => {
  const payload = payloadFor({
    evalSteps: 0.1,
    earlyStoppingPatience: 3,
    datasetEvalSplit: "test",
    packing: true,
    trainOnCompletions: true,
    offloadLayers: "auto",
    drafterEnabled: true,
    loraBasePrecision: "fp8",
  });
  assert.equal(payload.eval_steps, 0);
  assert.equal(payload.eval_split, null);
  assert.equal(payload.early_stopping_patience, 0);
  assert.equal(payload.packing, false);
  assert.equal(payload.train_on_completions, false);
  assert.equal(payload.offload_layers, "auto");
  assert.equal(payloadFor({ offloadLayers: 6 }).offload_layers, 6);
  assert.equal(payloadFor({ offloadLayers: 0 }).offload_layers, 0);
  assert.equal(payload.drafter, undefined);
  assert.equal(payload.lora_base_precision, "default");
});

test("supervised and GRPO runs never send preference", () => {
  assert.equal(payloadFor({ trainingMethod: "lora" }).preference, undefined);
  assert.equal(payloadFor({ trainingMethod: "grpo" }).preference, undefined);
  assert.equal(payloadFor({ trainingMethod: "lora" }).training_type, "LoRA/QLoRA");
});

test("validation refuses preference settings the backend would refuse", () => {
  assert.equal(validateTrainingConfig(configFor({})).ok, true);
  const errorFor = (patch: Partial<TrainingConfigState>, device?: string) =>
    validateTrainingConfig(configFor(patch), device).errorKey;
  const kto = { ...DEFAULT_PREFERENCE_CONFIG, method: "kto" as const };
  assert.equal(
    errorFor({ preference: kto, batchSize: 1 }),
    "studio.training.validation.preferenceKtoBatchSize",
  );
  assert.equal(
    errorFor({ preference: { ...kto, lossType: "apo_zero_unpaired" }, batchSize: 1 }),
    null,
  );
  assert.equal(
    errorFor({ preference: { ...DEFAULT_PREFERENCE_CONFIG, beta: 0 } }),
    "studio.training.validation.preferenceBeta",
  );
  assert.equal(
    errorFor({
      contextLength: 512,
      preference: { ...DEFAULT_PREFERENCE_CONFIG, maxPromptLength: 512 },
    }),
    "studio.training.validation.preferencePromptLength",
  );
  const vision = { modelType: "vision", isVisionModel: true } as const;
  assert.equal(errorFor(vision), null);
  for (const dataset of [{ isDatasetImage: true }, { isDatasetAudio: true }]) {
    assert.equal(
      errorFor({ ...vision, ...dataset }),
      "studio.training.validation.preferenceTextOnly",
    );
  }
  assert.equal(
    errorFor({ datasetStreaming: true, maxSteps: 10 }),
    "studio.training.validation.preferenceTextOnly",
  );
  assert.notEqual(errorFor({}, "mac"), null);
  assert.equal(isPreferenceSupported("text", "cuda"), true);
  assert.equal(isPreferenceSupported("vision", "cuda", { isVisionModel: true }), true);
  assert.equal(isPreferenceSupported("text", "mac"), false);
});

test("history reads a stored DPO / ORPO / KTO run back as preference", () => {
  for (const method of ["dpo", "orpo", "kto"]) {
    assert.equal(parseBackendTrainingMethod("LoRA/QLoRA", false, method), "preference");
  }
  assert.equal(parseBackendTrainingMethod("KTO", true), "preference");
  assert.equal(parseBackendTrainingMethod("LoRA/QLoRA", false, "grpo"), "grpo");
  assert.equal(parseBackendTrainingMethod("LoRA/QLoRA", true, null), "qlora");
});

test("switching to preference takes its learning rate and back restores the LoRA one", () => {
  const lora = configFor({ trainingMethod: "lora", learningRate: 2e-4 });
  const toPref = buildTrainingMethodPatch(lora, "preference");
  assert.equal(toPref.learningRate, LR_DEFAULT_PREFERENCE);
  const back = buildTrainingMethodPatch(
    { ...lora, ...toPref, trainingMethod: "preference" },
    "lora",
  );
  assert.equal(back.learningRate, 2e-4);
});

const CUSTOM = {
  ...DEFAULT_PREFERENCE_CONFIG,
  method: "kto" as const,
  promptColumn: "question",
  completionColumn: "response",
  labelColumn: "is_good",
  systemPrompt: "Be helpful.",
  beta: 0.2,
  lossType: "kto" as const,
  desirableWeight: 1.33,
  undesirableWeight: 1,
};

test("YAML export carries the preference settings only for preference runs, and they import back", () => {
  const yamlText = serializeConfigToYaml(configFor({ preference: CUSTOM }), false);
  assert.match(yamlText, /preference_method: kto/);
  const imported = parseYamlConfig(yamlText);
  assert.deepEqual(
    preferenceConfigFrom(imported.training?.preference, imported.training?.preference_method),
    CUSTOM,
  );
  assert.doesNotMatch(
    serializeConfigToYaml(configFor({ trainingMethod: "lora" }), false),
    /preference/,
  );
});

test("duplicating a preference run restores the method and its settings", () => {
  const selections = runConfigDraftSelections({
    model_name: "unsloth/Qwen2.5-0.5B-Instruct",
    training_type: "LoRA/QLoRA",
    load_in_4bit: true,
    rl_method: "kto",
    preference: preferenceRequestFrom(CUSTOM),
  });
  assert.equal(selections.trainingMethod, "preference");
  assert.deepEqual(selections.preference, CUSTOM);
  const supervised = runConfigDraftSelections({
    model_name: "m",
    training_type: "LoRA/QLoRA",
    load_in_4bit: true,
  });
  assert.equal("preference" in supervised, false);
});

test("preference metrics from the progress stream keep finite numbers only", () => {
  assert.deepEqual(
    parseRlMetrics({
      chosen_reward: 0.5,
      rejected_reward: -0.25,
      reward_margin: 0.75,
      reward_accuracy: 1,
      log_odds_ratio: Number.NaN,
      nll_loss: "x",
    }),
    { chosen_reward: 0.5, rejected_reward: -0.25, reward_margin: 0.75, reward_accuracy: 1 },
  );
});

test("every locale has the preference strings", async () => {
  const { readdirSync } = await import("node:fs");
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  for (const file of readdirSync(dir).filter((f) => f.endsWith(".ts"))) {
    const mod = await import(new URL(file, dir).href);
    const locale = Object.values(mod)[0] as typeof en;
    assert.ok(locale.studio.methods.preference?.label, file);
    assert.ok(locale.studio.params.preferenceSettings, file);
    assert.ok(locale.studio.training.validation.preferenceKtoBatchSize, file);
    assert.ok(locale.studio.charts.preferenceRewards, file);
  }
});
