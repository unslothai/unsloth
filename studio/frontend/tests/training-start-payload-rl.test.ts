// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";

registerBundlerResolver();
const { buildTrainingStartPayload } =
  await import("../src/features/training/api/mappers.ts");
const { initialTrainingConfigState } =
  await import("../src/features/training/stores/training-config-policy.ts");

const BASE: TrainingConfigState = {
  ...initialTrainingConfigState,
  modelType: "text",
  selectedModel: "unsloth/Qwen3-4B-Base",
  trainingMethod: "lora",
  datasetSource: "huggingface",
  dataset: "openai/gsm8k",
  datasetSplit: "train",
  datasetManualMapping: { question: "user", answer: "assistant" },
  rlRoleMapping: { question: "prompt", answer: "answer" },
};

test("SFT payload is unchanged: objective sft, chat mapping, no GRPO rewards", () => {
  const payload = buildTrainingStartPayload(BASE, null);
  assert.equal(payload.objective, "sft");
  assert.deepEqual(payload.custom_format_mapping, {
    question: "user",
    answer: "assistant",
  });
  assert.deepEqual(payload.grpo_rewards, []);
  assert.equal(payload.rl_beta, null);
  assert.equal(payload.rl_system_prompt, null);
});

test("a raw text format left over from SFT is not sent with an RL objective", () => {
  const raw = { ...BASE, datasetFormat: "raw" as const };
  assert.equal(buildTrainingStartPayload(raw, null).format_type, "raw");
  for (const trainingObjective of ["dpo", "orpo", "grpo"] as const) {
    const payload = buildTrainingStartPayload({ ...raw, trainingObjective }, null);
    assert.equal(payload.format_type, "auto");
  }
});

test("GRPO sends RL roles instead of chat roles, plus its rewards", () => {
  const payload = buildTrainingStartPayload(
    {
      ...BASE,
      trainingObjective: "grpo",
      trainOnCompletions: true,
      packing: true,
      datasetSource: "huggingface",
      dataset: "org/data",
      datasetStreaming: true,
      rlBeta: 0.04,
      grpoRewards: [{ name: "exact-answer", weight: 2 }],
    },
    null,
  );
  assert.equal(payload.objective, "grpo");
  assert.deepEqual(payload.custom_format_mapping, {
    question: "prompt",
    answer: "answer",
  });
  assert.deepEqual(payload.grpo_rewards, [{ name: "exact-answer", weight: 2 }]);
  assert.equal(payload.rl_beta, 0.04);
  assert.equal(payload.train_on_completions, false);
  assert.equal(payload.packing, false);
  assert.equal(payload.dataset_streaming, false);
  assert.equal(payload.grpo_variant, "dapo");
  assert.equal(payload.grpo_enable_thinking, false);
  assert.match(payload.rl_system_prompt ?? "", /<reasoning>/);
});

test("GRPO sends the loss variant and its clip/mask options; DPO drops them", () => {
  const grpo = buildTrainingStartPayload(
    {
      ...BASE,
      trainingObjective: "grpo",
      grpoVariant: "gspo",
      grpoMaskTruncatedCompletions: true,
      grpoEpsilonHigh: 0.28,
    },
    null,
  );
  assert.equal(grpo.grpo_variant, "gspo");
  assert.equal(grpo.grpo_mask_truncated_completions, true);
  assert.equal(grpo.grpo_epsilon_high, 0.28);
  const dpo = buildTrainingStartPayload(
    {
      ...BASE,
      trainingObjective: "dpo",
      grpoMaskTruncatedCompletions: true,
      grpoEpsilonHigh: 0.28,
    },
    null,
  );
  assert.equal(dpo.grpo_mask_truncated_completions, false);
  assert.equal(dpo.grpo_epsilon_high, null);
});

test("the format warm-up is sent only with GRPO and the reasoning format", () => {
  const on = buildTrainingStartPayload(
    {
      ...BASE,
      trainingObjective: "grpo",
      grpoReasoningFormat: true,
      grpoFormatWarmupSteps: 100,
    },
    null,
  );
  assert.equal(on.grpo_reasoning_format, true);
  assert.equal(on.grpo_format_warmup_steps, 100);
  const off = buildTrainingStartPayload(
    {
      ...BASE,
      trainingObjective: "grpo",
      grpoReasoningFormat: false,
      grpoFormatWarmupSteps: 100,
    },
    null,
  );
  assert.equal(off.grpo_format_warmup_steps, 0);
  const dpo = buildTrainingStartPayload(
    {
      ...BASE,
      trainingObjective: "dpo",
      grpoReasoningFormat: true,
      grpoFormatWarmupSteps: 100,
    },
    null,
  );
  assert.equal(dpo.grpo_reasoning_format, false);
  assert.equal(dpo.grpo_format_warmup_steps, 0);
});

test("GRPO sends the Python reward isolation; other objectives keep the default", () => {
  const grpo = buildTrainingStartPayload(
    { ...BASE, trainingObjective: "grpo", grpoPythonRewardIsolation: "auto" },
    null,
  );
  assert.equal(grpo.grpo_python_reward_isolation, "auto");
  const dpo = buildTrainingStartPayload(
    { ...BASE, trainingObjective: "dpo", grpoPythonRewardIsolation: "auto" },
    null,
  );
  assert.equal(dpo.grpo_python_reward_isolation, "required");
});

test("GRPO sends the system prompt with its whitespace; a blank one is none", () => {
  const prompt = "Think first.\nAnswer in <answer> tags.\n";
  const sent = buildTrainingStartPayload(
    { ...BASE, trainingObjective: "grpo", grpoSystemPrompt: prompt },
    null,
  );
  assert.equal(sent.rl_system_prompt, prompt);
  const blank = buildTrainingStartPayload(
    { ...BASE, trainingObjective: "grpo", grpoSystemPrompt: "  \n" },
    null,
  );
  assert.equal(blank.rl_system_prompt, null);
});

test("DPO does not send GRPO-only fields", () => {
  const payload = buildTrainingStartPayload(
    { ...BASE, trainingObjective: "dpo", grpoMaxCompletionLength: 512 },
    null,
  );
  assert.equal(payload.objective, "dpo");
  assert.deepEqual(payload.grpo_rewards, []);
  assert.equal(payload.grpo_max_completion_length, null);
});

test("CPT always trains as SFT even if a stale objective is persisted", () => {
  const payload = buildTrainingStartPayload(
    { ...BASE, trainingMethod: "cpt", trainingObjective: "grpo" },
    null,
  );
  assert.equal(payload.objective, "sft");
  assert.deepEqual(payload.grpo_rewards, []);
});

test("embedding and audio models always start as SFT", async () => {
  const { effectiveTrainingObjective, rlObjectiveSupported } =
    await import("../src/features/training/lib/rl-roles.ts");
  for (const modelType of ["embeddings", "audio", "decision"]) {
    const state = { modelType, trainingObjective: "grpo" as const };
    assert.equal(rlObjectiveSupported(state), false, modelType);
    assert.equal(effectiveTrainingObjective(state), "sft", modelType);
  }
  assert.equal(
    effectiveTrainingObjective({ modelType: "text", trainingObjective: "dpo" }),
    "dpo",
  );
  assert.equal(
    effectiveTrainingObjective({
      modelType: "text",
      isEmbeddingModel: true,
      trainingObjective: "dpo",
    }),
    "sft",
  );
});

test("image and audio datasets always start as SFT", async () => {
  const { effectiveTrainingObjective } =
    await import("../src/features/training/lib/rl-roles.ts");
  for (const flags of [{ isDatasetImage: true }, { isDatasetAudio: true }]) {
    assert.equal(
      effectiveTrainingObjective({
        modelType: "vision",
        trainingObjective: "grpo",
        ...flags,
      }),
      "sft",
    );
  }
});

test("the drafter is sent for SFT only: its phase reads tokenized SFT rows", () => {
  const sft = buildTrainingStartPayload(
    { ...BASE, drafterEnabled: true },
    null,
  );
  assert.ok(sft.drafter);
  for (const trainingObjective of ["dpo", "orpo", "grpo"] as const) {
    const payload = buildTrainingStartPayload(
      { ...BASE, drafterEnabled: true, trainingObjective },
      null,
    );
    assert.equal(payload.drafter, undefined, trainingObjective);
  }
});

test("a text-diffusion model trains SFT even with GRPO selected", () => {
  const payload = buildTrainingStartPayload(
    { ...BASE, selectedModel: "GSAI-ML/LLaDA-8B-Instruct", trainingObjective: "grpo" },
    null,
  );
  assert.equal(payload.objective, "sft");
  assert.equal(
    buildTrainingStartPayload({ ...BASE, trainingObjective: "grpo" }, null).objective,
    "grpo",
  );
});

test("Start is blocked with no GRPO reward or every weight at 0", async () => {
  const { validateTrainingConfig } = await import(
    "../src/features/training/lib/validation.ts"
  );
  const grpo = {
    ...BASE,
    trainingObjective: "grpo" as const,
    grpoRewards: [
      { name: "exact-answer", weight: 0 },
      { name: "strict-xml-format", weight: 0 },
    ],
  };
  assert.deepEqual(validateTrainingConfig(grpo, "cuda"), {
    ok: false,
    errorKey: "rl.rewards.allZeroWeights",
  });
  const oneOn = { ...grpo, grpoRewards: [{ name: "exact-answer", weight: 1 }, grpo.grpoRewards[1]] };
  assert.equal(validateTrainingConfig(oneOn, "cuda").ok, true);
  assert.deepEqual(validateTrainingConfig({ ...grpo, grpoRewards: [] }, "cuda"), {
    ok: false,
    errorKey: "rl.rewards.empty",
  });
  const longPrompt = { ...oneOn, grpoSystemPrompt: "x".repeat(8001) };
  assert.deepEqual(validateTrainingConfig(longPrompt, "cuda"), {
    ok: false,
    errorKey: "rl.prompt.systemPromptTooLong",
  });
  assert.equal(
    validateTrainingConfig({ ...oneOn, grpoSystemPrompt: "x".repeat(8000) }, "cuda").ok,
    true,
  );
  const rewardsOf = (n: number) =>
    Array.from({ length: n }, (_, i) => ({ name: `r${i}`, weight: 1 }));
  assert.equal(validateTrainingConfig({ ...oneOn, grpoRewards: rewardsOf(16) }, "cuda").ok, true);
  assert.deepEqual(validateTrainingConfig({ ...oneOn, grpoRewards: rewardsOf(17) }, "cuda"), {
    ok: false,
    errorKey: "rl.rewards.tooMany",
  });
});
