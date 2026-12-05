// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const {
  buildTrainingStartPayload,
  normalizeTrainingStartRequest,
  trainingLoadsIn4Bit,
} = await import("../src/features/training/api/mappers.ts");
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { buildTrainingMethodPatch } = await import(
  "../src/features/training/stores/training-method-transition.ts"
);
const { mergeTrainingConfig, migrateTrainingConfig } = await import(
  "../src/features/training/stores/training-config-persistence.ts"
);
const { derivePreferenceMapping, isPreferenceMappingComplete } = await import(
  "../src/features/training/lib/preference-mapping.ts"
);
const { normalizeDpoMetricValues, toDpoMetricSeries } = await import(
  "../src/features/training/lib/dpo-metrics.ts"
);
const { drafterEligible } = await import(
  "../src/features/training/lib/drafter-config.ts"
);
const { validateTrainingConfig } = await import(
  "../src/features/training/lib/validation.ts"
);
const { parseYamlConfig, serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { mapBackendModelConfigToTrainingPatch } = await import(
  "../src/features/training/lib/model-defaults.ts"
);
const { useTrainingRuntimeStore } = await import(
  "../src/features/training/stores/training-runtime-store.ts"
);

const dpoConfig = {
  ...initialTrainingConfigState,
  selectedModel: "org/text-model",
  modelType: "text",
  trainingMethod: "dpo",
  learningRate: 5e-6,
  dpoBeta: 0.2,
  dpoLoadIn4Bit: false,
  datasetSource: "huggingface",
  dataset: "org/preferences",
  datasetFormat: "preference",
  datasetManualMapping: {
    question: "prompt",
    answer_good: "chosen",
    answer_bad: "rejected",
  },
  datasetSplit: "train",
  datasetStreaming: false,
} satisfies TrainingConfigState;

test("DPO payload preserves preference objective and LoRA precision", () => {
  const payload = buildTrainingStartPayload(dpoConfig, null);

  assert.equal(payload.training_type, "DPO");
  assert.equal(payload.format_type, "preference");
  assert.equal(payload.dpo_beta, 0.2);
  assert.equal(payload.load_in_4bit, false);
  assert.equal(payload.use_lora, true);
  assert.equal(payload.packing, false);
  assert.equal(payload.train_on_completions, false);
  assert.equal(payload.max_seq_length, dpoConfig.contextLength);
  assert.equal(payload.lora_r, dpoConfig.loraRank);
  assert.equal(Object.hasOwn(payload, "max_grad_norm"), false);
  const drafterConfig = { ...dpoConfig, drafterEnabled: true };
  const drafterPayload = buildTrainingStartPayload(drafterConfig, null);
  assert.equal(Object.hasOwn(drafterPayload, "drafter"), false);
  assert.equal(drafterEligible(drafterConfig), false);
});

test("DPO precision is independent of the preference objective", () => {
  assert.equal(trainingLoadsIn4Bit(dpoConfig), false);
  assert.equal(
    trainingLoadsIn4Bit({ ...dpoConfig, dpoLoadIn4Bit: true }),
    true,
  );
  assert.equal(
    trainingLoadsIn4Bit({ ...dpoConfig, trainingMethod: "qlora" }),
    true,
  );
});

test("DPO normalization keeps positive beta and explicit precision", () => {
  const payload = buildTrainingStartPayload(
    { ...dpoConfig, dpoLoadIn4Bit: true },
    null,
  );
  const normalized = normalizeTrainingStartRequest(payload);

  assert.equal(normalized.dpo_beta, 0.2);
  assert.equal(normalized.load_in_4bit, true);
  assert.equal(
    normalizeTrainingStartRequest({ ...payload, dpo_beta: 0 }).dpo_beta,
    0.1,
  );
  assert.equal(
    normalizeTrainingStartRequest({ ...payload, dpo_beta: 2 }).dpo_beta,
    0.1,
  );
});

test("preference mapping recognizes backend aliases without reusing columns", () => {
  const mapping = derivePreferenceMapping([
    "query",
    "chosen_response",
    "rejected_response",
  ]);

  assert.deepEqual(mapping, {
    query: "prompt",
    chosen_response: "chosen",
    rejected_response: "rejected",
  });
  assert.equal(isPreferenceMappingComplete(mapping), true);
  assert.equal(
    isPreferenceMappingComplete({ query: "prompt", chosen_response: "prompt" }),
    false,
  );
  assert.deepEqual(
    derivePreferenceMapping(["question", "winner", "loser"], {
      prompt: "question",
      chosen: "winner",
      rejected: "loser",
    }),
    { question: "prompt", winner: "chosen", loser: "rejected" },
  );
});

test("DPO validation permits mapping discovery but rejects unsupported runs", () => {
  const unmapped = { ...dpoConfig, datasetManualMapping: {} };
  assert.deepEqual(validateTrainingConfig(unmapped, "linux"), {
    ok: true,
    errorKey: null,
  });
  assert.equal(
    validateTrainingConfig({ ...dpoConfig, dpoBeta: 0 }, "linux").ok,
    false,
  );
  assert.equal(
    validateTrainingConfig({ ...dpoConfig, dpoBeta: -0.1 }, "linux").ok,
    false,
  );
  assert.equal(
    validateTrainingConfig({ ...dpoConfig, dpoBeta: 1.1 }, "linux").ok,
    false,
  );
  assert.equal(
    validateTrainingConfig({ ...dpoConfig, datasetStreaming: true }, "linux")
      .errorKey,
    "studio.training.validation.dpoStreamingUnsupported",
  );
  assert.equal(validateTrainingConfig(dpoConfig, "mac").ok, false);
  assert.equal(
    validateTrainingConfig({ ...dpoConfig, isVisionModel: true }, "linux").ok,
    false,
  );
  assert.equal(
    validateTrainingConfig({ ...dpoConfig, isDatasetAudio: true }, "linux").ok,
    false,
  );
  assert.equal(
    validateTrainingConfig({ ...dpoConfig, modelType: "decision" }, "linux")
      .errorKey,
    "studio.training.validation.dpoTextOnly",
  );
});

test("DPO method transitions use the DPO LR and restore adapter settings", () => {
  const lora = {
    ...initialTrainingConfigState,
    trainingMethod: "lora" as const,
    learningRate: 3e-5,
    datasetFormat: "chatml" as const,
    trainingMethodProvenance: {
      ...initialTrainingConfigState.trainingMethodProvenance,
      modelAdapterLearningRate: 3e-5,
    },
  };
  const dpo = { ...lora, ...buildTrainingMethodPatch(lora, "dpo") };

  assert.equal(dpo.learningRate, 5e-6);
  assert.equal(dpo.datasetFormat, "preference");
  assert.equal(dpo.packing, false);
  assert.equal(dpo.trainOnCompletions, false);
  assert.equal(dpo.trainingMethodProvenance?.datasetFormatBeforeDpo, "chatml");

  const restored = { ...dpo, ...buildTrainingMethodPatch(dpo, "lora") };
  assert.equal(restored.learningRate, 3e-5);
  assert.equal(restored.datasetFormat, "chatml");
});

test("DPO zero beta is rejected while LoRA precision survives persistence", () => {
  const migrated = migrateTrainingConfig(
    { trainingMethod: "dpo", dpoBeta: 0 },
    23,
  );
  assert.equal(migrated.dpoBeta, 0.1);
  assert.equal(migrated.dpoLoadIn4Bit, true);

  const merged = mergeTrainingConfig(
    { trainingMethod: "dpo", dpoBeta: 0, dpoLoadIn4Bit: false },
    initialTrainingConfigState as never,
  );
  assert.equal(merged.dpoBeta, 0.1);
  assert.equal(merged.dpoLoadIn4Bit, false);
  assert.equal(merged.datasetStreaming, false);
});

test("DPO YAML round-trips beta and precision", () => {
  const yaml = serializeConfigToYaml(dpoConfig, false);
  const parsed = parseYamlConfig(yaml);
  const patch = mapBackendModelConfigToTrainingPatch(parsed);

  assert.equal(parsed.training?.dpo_beta, 0.2);
  assert.equal(parsed.training?.load_in_4bit, false);
  assert.equal(patch.dpoBeta, 0.2);
  assert.equal(patch.dpoLoadIn4Bit, false);
});

test("DPO metric series pair sparse steps, sort, deduplicate, and filter values", () => {
  const key = "dpo_chosen_rewards";
  assert.deepEqual(
    toDpoMetricSeries(
      "chosenRewards",
      { [key]: [2, Number.NaN, 1, 3] },
      { [key]: [4, 5, 2, 4] },
    ),
    [
      { step: 2, value: 1 },
      { step: 4, value: 3 },
    ],
  );
  assert.deepEqual(
    normalizeDpoMetricValues({
      dpo_chosen_rewards: 1,
      dpo_rejected_rewards: Number.POSITIVE_INFINITY,
      unknown: 4,
    }),
    { dpo_chosen_rewards: 1 },
  );
});

test("DPO live progress and persisted metrics hydrate the same runtime history", () => {
  const runtime = useTrainingRuntimeStore.getState();
  runtime.resetRuntime();
  useTrainingRuntimeStore.setState({ jobId: "dpo-job" });
  runtime.applyProgress({
    job_id: "dpo-job",
    step: 2,
    total_steps: 10,
    loss: 0.5,
    learning_rate: 5e-6,
    progress_percent: 20,
    epoch: 1,
    elapsed_seconds: 2,
    eta_seconds: 8,
    grad_norm: 1,
    num_tokens: 100,
    eval_loss: null,
    dpo_metrics: { dpo_chosen_rewards: 0.75 },
  });
  assert.deepEqual(useTrainingRuntimeStore.getState().chosenRewardsHistory, [
    { step: 2, value: 0.75 },
  ]);

  runtime.applyMetrics({
    job_id: "dpo-job",
    loss_history: [0.5],
    lr_history: [5e-6],
    step_history: [2],
    grad_norm_history: [],
    grad_norm_step_history: [],
    dpo_metric_history: {
      dpo_chosen_rewards: [0.5, 0.75],
      dpo_reward_accuracies: [0.6],
    },
    dpo_metric_step_history: {
      dpo_chosen_rewards: [1, 2],
      dpo_reward_accuracies: [2],
    },
    current_loss: 0.5,
    current_lr: 5e-6,
    current_step: 2,
  });
  assert.deepEqual(useTrainingRuntimeStore.getState().chosenRewardsHistory, [
    { step: 1, value: 0.5 },
    { step: 2, value: 0.75 },
  ]);
  assert.deepEqual(useTrainingRuntimeStore.getState().rewardAccuraciesHistory, [
    { step: 2, value: 0.6 },
  ]);
});

test("DPO status hydration uses per-metric steps", () => {
  const runtime = useTrainingRuntimeStore.getState();
  runtime.resetRuntime();
  runtime.applyStatus({
    job_id: "dpo-status-job",
    phase: "training",
    is_training_running: true,
    eval_enabled: false,
    message: "Training",
    error: null,
    metric_history: {
      steps: [1, 3],
      dpo_reward_margins: [0.1, 0.4],
      dpo_reward_margins_steps: [2, 4],
    },
  });

  assert.deepEqual(useTrainingRuntimeStore.getState().rewardMarginsHistory, [
    { step: 2, value: 0.1 },
    { step: 4, value: 0.4 },
  ]);
});
