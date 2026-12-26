// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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
const { serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const {
  isGrpoSupported,
  isTextDataset,
  parseBackendTrainingMethod,
  toBackendTrainingType,
} = await import("../src/features/training/lib/training-methods.ts");
const { buildTrainingMethodPatch } = await import(
  "../src/features/training/stores/training-method-transition.ts"
);
const { TRAINING_METHOD_ORDER, TRAINING_METHOD_META } = await import(
  "../src/features/training/lib/training-method-meta.ts"
);
const { parseRlMetrics } = await import(
  "../src/features/training/lib/training-sse-stream.ts"
);
const { upsertRlPoint, mergeRlHistory } = await import(
  "../src/features/training/stores/training-runtime-store.ts"
);
const { grpoConfigFrom, grpoRequestFrom } = await import(
  "../src/features/training/lib/grpo-config.ts"
);
const { parseYamlConfig } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { runConfigDraftSelections } = await import(
  "../src/features/training/lib/run-config-draft.ts"
);
const { DEFAULT_GRPO_CONFIG, LR_DEFAULT_GRPO } = await import(
  "../src/config/training.ts"
);
const { en } = await import("../src/i18n/locales/en.ts");

function configFor(patch: Partial<TrainingConfigState>): TrainingConfigState {
  return {
    ...initialTrainingConfigState,
    modelType: "text",
    selectedModel: "unsloth/Qwen2.5-0.5B-Instruct",
    datasetSource: "huggingface",
    dataset: "openai/gsm8k",
    datasetSplit: "train",
    trainingMethod: "grpo",
    batchSize: 4,
    gradientAccumulation: 2,
    ...patch,
  };
}

const payloadFor = (patch: Partial<TrainingConfigState> = {}) =>
  buildTrainingStartPayload(configFor(patch), null);

test("GRPO is a method card after CPT with its own strings", () => {
  assert.equal(TRAINING_METHOD_ORDER.at(-1), "grpo");
  assert.equal(TRAINING_METHOD_META.grpo.labelKey, "studio.methods.grpo.label");
  assert.equal(en.studio.methods.grpo.label, "GRPO");
  assert.equal(toBackendTrainingType("grpo"), "GRPO");
});

test("a GRPO run posts training_type GRPO with its settings", () => {
  const payload = payloadFor();
  assert.equal(payload.training_type, "GRPO");
  assert.equal(payload.use_lora, true);
  assert.deepEqual(payload.grpo, {
    prompt_column: null,
    answer_column: null,
    system_prompt: null,
    num_generations: 4,
    max_completion_length: 256,
    temperature: 1,
    beta: null,
    loss_type: null,
    use_vllm: false,
    vllm_gpu_memory_utilization: null,
    importance_sampling_correction: null,
    rewards: [
      { type: "numeric_match", weight: 2 },
      { type: "xml_format", weight: 0.5 },
    ],
  });
});

test("GRPO turns off early stopping, packing, completion masking, offload and drafters", () => {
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
  // Evaluation scores the rewards on the held-out prompts.
  assert.equal(payload.eval_steps, 0.1);
  assert.equal(payload.eval_split, "test");
  assert.equal(payload.early_stopping_patience, 0);
  assert.equal(payload.packing, false);
  assert.equal(payload.train_on_completions, false);
  assert.equal(payload.offload_layers, 0);
  assert.equal(payload.drafter, undefined);
  assert.equal(payload.lora_base_precision, "default");
});

test("GRPO follows the checkpoint for 4-bit: a bnb-4bit repo loads in 4-bit", () => {
  assert.equal(payloadFor().load_in_4bit, false);
  assert.equal(
    payloadFor({ selectedModel: "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit" })
      .load_in_4bit,
    true,
  );
});

test("blank columns are auto-detect, set ones are sent trimmed", () => {
  const grpo = payloadFor({
    grpo: {
      ...DEFAULT_GRPO_CONFIG,
      promptColumn: " question ",
      answerColumn: "",
      systemPrompt: "  Think step by step. ",
    },
  }).grpo;
  assert.equal(grpo?.prompt_column, "question");
  assert.equal(grpo?.answer_column, null);
  assert.equal(grpo?.system_prompt, "Think step by step.");
});

test("reward parameters are sent only for the reward that reads them", () => {
  const grpo = payloadFor({
    grpo: {
      ...DEFAULT_GRPO_CONFIG,
      rewards: [
        { type: "regex_match", weight: 0.5, pattern: "<answer>\\d+</answer>", tolerance: 2 },
        { type: "numeric_match", weight: 1, tolerance: 0.01, pattern: "x" },
        { type: "length_penalty", weight: 0.2, targetChars: 300 },
        { type: "exact_match", weight: 1, targetChars: 5 },
      ],
    },
  }).grpo;
  assert.deepEqual(grpo?.rewards, [
    { type: "regex_match", weight: 0.5, pattern: "<answer>\\d+</answer>" },
    { type: "numeric_match", weight: 1, tolerance: 0.01 },
    { type: "length_penalty", weight: 0.2, target_chars: 300 },
    { type: "exact_match", weight: 1 },
  ]);
});

test("vLLM-only settings are dropped while vLLM is off", () => {
  const off = payloadFor({
    grpo: {
      ...DEFAULT_GRPO_CONFIG,
      vllmGpuMemoryUtilization: 0.5,
      importanceSamplingCorrection: false,
    },
  }).grpo;
  assert.equal(off?.vllm_gpu_memory_utilization, null);
  assert.equal(off?.importance_sampling_correction, null);
  const on = payloadFor({
    grpo: {
      ...DEFAULT_GRPO_CONFIG,
      useVllm: true,
      vllmGpuMemoryUtilization: 0.5,
      importanceSamplingCorrection: false,
    },
  }).grpo;
  assert.equal(on?.use_vllm, true);
  assert.equal(on?.vllm_gpu_memory_utilization, 0.5);
  assert.equal(on?.importance_sampling_correction, false);
});

test("supervised runs never send grpo", () => {
  for (const trainingMethod of ["qlora", "lora", "full", "cpt"] as const) {
    assert.equal(payloadFor({ trainingMethod }).grpo, undefined, trainingMethod);
  }
});

test("validation refuses GRPO settings the backend would refuse", () => {
  assert.equal(validateTrainingConfig(configFor({})).ok, true);
  const errorFor = (patch: Partial<TrainingConfigState>, device?: string) =>
    validateTrainingConfig(configFor(patch), device).errorKey;
  assert.equal(
    errorFor({ grpo: { ...DEFAULT_GRPO_CONFIG, rewards: [] } }),
    "studio.training.validation.grpoRewardsRequired",
  );
  assert.equal(
    errorFor({
      grpo: { ...DEFAULT_GRPO_CONFIG, rewards: [{ type: "exact_match", weight: 0 }] },
    }),
    "studio.training.validation.grpoRewardsRequired",
  );
  assert.equal(
    errorFor({
      grpo: {
        ...DEFAULT_GRPO_CONFIG,
        rewards: [{ type: "regex_match", weight: 1, pattern: "  " }],
      },
    }),
    "studio.training.validation.grpoPatternRequired",
  );
  // Python-only syntax that JavaScript's RegExp rejects; the backend compiles and validates it.
  for (const pattern of ["(?i)answer", "(?P<answer>\\d+)"]) {
    assert.equal(
      errorFor({
        grpo: { ...DEFAULT_GRPO_CONFIG, rewards: [{ type: "regex_match", weight: 1, pattern }] },
      }),
      null,
      pattern,
    );
  }
  assert.equal(
    errorFor({ batchSize: 3, gradientAccumulation: 1 }),
    "studio.training.validation.grpoGroupSize",
  );
  assert.equal(
    errorFor({ contextLength: 256 }),
    "studio.training.validation.grpoCompletionLength",
  );
  const vision = { modelType: "vision", isVisionModel: true } as const;
  assert.equal(errorFor(vision), null);
  assert.equal(errorFor({ ...vision, isAudioModel: true, isDatasetImage: false }), null);
  for (const dataset of [{ isDatasetImage: true }, { isDatasetAudio: true }]) {
    assert.equal(
      errorFor({ ...vision, ...dataset }),
      "studio.training.validation.grpoTextOnly",
    );
  }
  assert.equal(
    errorFor({ datasetStreaming: true, maxSteps: 10 }),
    "studio.training.validation.grpoTextOnly",
  );
  assert.notEqual(errorFor({}, "mac"), null);
});

test("GRPO is offered for text and vision models on a GPU only", () => {
  assert.equal(isGrpoSupported("text", "cuda"), true);
  assert.equal(isGrpoSupported(null, undefined), true);
  for (const modelType of ["audio", "embeddings", "decision"] as const) {
    assert.equal(isGrpoSupported(modelType, "cuda"), false, modelType);
  }
  assert.equal(isGrpoSupported("text", "mac"), false);
  assert.equal(isGrpoSupported("vision", "mac", { isVisionModel: true }), false);
  assert.equal(isGrpoSupported("vision", "cuda", { isVisionModel: true }), true);
  // Gemma 4 E2B reads images and audio; a speech model reads audio only.
  assert.equal(isGrpoSupported("vision", "cuda", { isVisionModel: true, isAudioModel: true }), true);
  assert.equal(isGrpoSupported("text", "cuda", { isAudioModel: true }), false);
});

test("only a dataset known to have images or audio is refused", () => {
  const dataset = { isDatasetImage: null, isDatasetAudio: false };
  assert.equal(isTextDataset(dataset), true);
  assert.equal(isTextDataset({ ...dataset, isDatasetImage: false }), true);
  assert.equal(isTextDataset({ ...dataset, isDatasetImage: true }), false);
  assert.equal(isTextDataset({ ...dataset, isDatasetAudio: true }), false);
});

test("history reads a stored GRPO run back as GRPO", () => {
  assert.equal(parseBackendTrainingMethod("LoRA/QLoRA", false, "grpo"), "grpo");
  assert.equal(parseBackendTrainingMethod("GRPO", true), "grpo");
  assert.equal(parseBackendTrainingMethod("LoRA/QLoRA", true, null), "qlora");
});

test("switching to GRPO takes the GRPO learning rate and back restores the LoRA one", () => {
  const lora = configFor({ trainingMethod: "lora", learningRate: 2e-4 });
  const toGrpo = buildTrainingMethodPatch(lora, "grpo");
  assert.equal(toGrpo.learningRate, LR_DEFAULT_GRPO);
  const back = buildTrainingMethodPatch(
    { ...lora, ...toGrpo, trainingMethod: "grpo" },
    "lora",
  );
  assert.equal(back.learningRate, 2e-4);
});

test("YAML export carries the GRPO settings only for GRPO runs", () => {
  assert.match(serializeConfigToYaml(configFor({}), false), /grpo:\n\s+prompt_column: null/);
  assert.doesNotMatch(
    serializeConfigToYaml(configFor({ trainingMethod: "lora" }), false),
    /grpo:/,
  );
});

const CUSTOM_GRPO = {
  ...DEFAULT_GRPO_CONFIG,
  promptColumn: "question",
  answerColumn: "answer",
  systemPrompt: "Think first.",
  numGenerations: 8,
  maxCompletionLength: 512,
  temperature: 0.7,
  beta: 0.04,
  lossType: "dr_grpo" as const,
  rewards: [
    { type: "regex_match" as const, weight: 0.5, pattern: "(?P<a>\\d+)" },
    { type: "numeric_match" as const, weight: 2, tolerance: 0.01 },
    { type: "length_penalty" as const, weight: 1, targetChars: 300 },
  ],
};

test("GRPO settings survive a YAML export and import", () => {
  const yamlText = serializeConfigToYaml(configFor({ grpo: CUSTOM_GRPO }), false);
  const imported = parseYamlConfig(yamlText);
  assert.deepEqual(grpoConfigFrom(imported.training?.grpo), CUSTOM_GRPO);
});

test("duplicating a GRPO run restores the method and its settings", () => {
  const selections = runConfigDraftSelections({
    model_name: "unsloth/Qwen2.5-0.5B-Instruct",
    training_type: "LoRA/QLoRA",
    load_in_4bit: true,
    rl_method: "grpo",
    grpo: grpoRequestFrom(CUSTOM_GRPO),
  });
  assert.equal(selections.trainingMethod, "grpo");
  assert.deepEqual(selections.grpo, CUSTOM_GRPO);
  const supervised = runConfigDraftSelections({
    model_name: "m",
    training_type: "LoRA/QLoRA",
    load_in_4bit: true,
  });
  assert.equal(supervised.trainingMethod, "qlora");
  assert.equal("grpo" in supervised, false);
});

test("RL metrics from the progress stream keep finite numbers only", () => {
  assert.equal(parseRlMetrics(null), null);
  assert.equal(parseRlMetrics({ reward: "x" }), null);
  assert.deepEqual(
    parseRlMetrics({
      reward: 1.5,
      reward_std: Number.NaN,
      kl: 0.01,
      completion_length: 120,
      rewards: { numeric_match: 0.75, bad: "y" },
    }),
    { reward: 1.5, kl: 0.01, completion_length: 120, rewards: { numeric_match: 0.75 } },
  );
});

test("RL history keeps one record per step, in step order", () => {
  let history = upsertRlPoint([], { step: 2, reward: 1 });
  history = upsertRlPoint(history, { step: 1, reward: 0.5 });
  history = upsertRlPoint(history, { step: 2, reward: 1.25 });
  assert.deepEqual(history, [
    { step: 1, reward: 0.5 },
    { step: 2, reward: 1.25 },
  ]);
});

test("GRPO keeps reward options the UI has no control for", () => {
  const saved = {
    rewards: [
      { type: "regex_match", weight: 1, pattern: "^\\d+$", full_match: true },
      { type: "exact_match", weight: 2, extract: "boxed", case_sensitive: true },
      { type: "xml_format", weight: 0.5, think_tag: "reason", answer_tag: null },
      { type: "numeric_match", weight: 1, extract: "bogus" },
    ],
  };
  const request = grpoRequestFrom(grpoConfigFrom(saved));
  assert.equal(
    grpoRequestFrom(grpoConfigFrom({ max_prompt_length: 384 })).max_prompt_length,
    384,
  );
  assert.equal("max_prompt_length" in request, false);
  assert.deepEqual(request.rewards, [
    { type: "regex_match", weight: 1, pattern: "^\\d+$", full_match: true },
    { type: "exact_match", weight: 2, extract: "boxed", case_sensitive: true },
    { type: "xml_format", weight: 0.5, think_tag: "reason", answer_tag: null },
    { type: "numeric_match", weight: 1 },
  ]);
});

test("GRPO history replay merges by step in one pass", () => {
  const current = [
    { step: 1, reward: 0.5 },
    { step: 3, reward: 0.75 },
  ];
  assert.equal(mergeRlHistory(current, undefined), current);
  const invalid = [{ step: Number.NaN, reward: 9 }];
  assert.equal(mergeRlHistory(current, invalid), current);
  const incoming = Array.from({ length: 5000 }, (_, i) => ({
    step: 5000 - i,
    reward: i,
  }));
  incoming.push({ step: 3, reward: 2 });
  const merged = mergeRlHistory(current, incoming);
  assert.equal(merged.length, 5000);
  assert.deepEqual(merged[0], { step: 1, reward: 4999 });
  assert.deepEqual(merged[2], { step: 3, reward: 2 });
  assert.ok(merged.every((p, i) => i === 0 || merged[i - 1].step < p.step));
});

test("GRPO keeps the LoRA+ ratio and PiSSA init, and validates the ratio", () => {
  const payload = payloadFor({ loraVariant: "pissa", loraPlusRatio: 16 });
  assert.equal(payload.use_pissa, true);
  assert.equal(payload.loraplus_lr_ratio, 16);
  assert.equal(payload.early_stopping_patience, 0);
  assert.equal(
    validateTrainingConfig(configFor({ loraPlusRatio: 0 })).errorKey,
    "studio.training.validation.loraPlusRatioRange",
  );
});

test("GRPO evaluation stays off unless an eval interval is set", () => {
  const payload = payloadFor();
  assert.equal(payload.eval_steps, 0);
  assert.equal(payload.eval_split, null);
});

test("GRPO eval metrics parse and merge into the trained step's point", () => {
  assert.deepEqual(
    parseRlMetrics({
      eval_reward: 0.5,
      eval_reward_std: "x",
      eval_completion_length: 40,
      eval_rewards: { exact_match: 0.5, bad: Number.NaN },
    }),
    { eval_reward: 0.5, eval_completion_length: 40, eval_rewards: { exact_match: 0.5 } },
  );
  let history = upsertRlPoint([], { step: 4, reward: 0.25, kl: 0.01 });
  history = upsertRlPoint(history, { step: 4, eval_reward: 0.5 });
  assert.deepEqual(history, [{ step: 4, reward: 0.25, kl: 0.01, eval_reward: 0.5 }]);
  assert.deepEqual(
    mergeRlHistory(history, [{ step: 4, eval_reward: 0.75 }]),
    [{ step: 4, reward: 0.25, kl: 0.01, eval_reward: 0.75 }],
  );
});

test("the GRPO reward chart draws the eval reward line only when there is one", () => {
  const charts = readFileSync(
    new URL("../src/features/studio/sections/charts-content.tsx", import.meta.url),
    "utf8",
  );
  assert.match(charts, /eval_reward: point\.eval_reward/);
  assert.match(charts, /hasEvalReward\s*\?\s*\[\s*\{\s*key: "eval_reward"/);
  assert.equal(en.studio.charts.grpoEvalReward, "Eval reward");
});
