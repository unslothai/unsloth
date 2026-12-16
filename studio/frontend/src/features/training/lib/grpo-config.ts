// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GrpoConfig, GrpoReward } from "@/config/training";
import type { TranslationKey } from "@/i18n";
import type { GrpoRewardRequest, GrpoTrainingRequest } from "../types/api";

function blankToNull(value: string): string | null {
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function rewardRequest(reward: GrpoReward): GrpoRewardRequest {
  const out: GrpoRewardRequest = { type: reward.type, weight: reward.weight };
  if (reward.type === "regex_match") {
    out.pattern = reward.pattern ?? "";
  }
  if (reward.type === "numeric_match" && reward.tolerance != null) {
    out.tolerance = reward.tolerance;
  }
  if (reward.type === "length_penalty" && reward.targetChars != null) {
    out.target_chars = reward.targetChars;
  }
  return out;
}

/** The grpo section of /api/train/start; vLLM-only fields are dropped when vLLM is off. */
export function grpoRequestFrom(config: GrpoConfig): GrpoTrainingRequest {
  return {
    prompt_column: blankToNull(config.promptColumn),
    answer_column: blankToNull(config.answerColumn),
    system_prompt: blankToNull(config.systemPrompt),
    num_generations: config.numGenerations,
    max_completion_length: config.maxCompletionLength,
    temperature: config.temperature,
    beta: config.beta,
    loss_type: config.lossType,
    use_vllm: config.useVllm,
    vllm_gpu_memory_utilization: config.useVllm
      ? config.vllmGpuMemoryUtilization
      : null,
    importance_sampling_correction: config.useVllm
      ? config.importanceSamplingCorrection
      : null,
    rewards: config.rewards.map(rewardRequest),
  };
}

function validPattern(pattern: string | undefined): boolean {
  if (!pattern?.trim()) {
    return false;
  }
  try {
    // Python and JavaScript syntax differ at the edges; the backend has the final word (a 400).
    new RegExp(pattern);
    return true;
  } catch {
    return false;
  }
}

/** The first GRPO setting the backend would refuse, as a validation message key. */
export function grpoValidationError(
  config: GrpoConfig,
  batchSize: number,
  gradientAccumulation: number,
  contextLength: number,
): TranslationKey | null {
  if (
    config.rewards.length === 0 ||
    config.rewards.every((reward) => !reward.weight)
  ) {
    return "studio.training.validation.grpoRewardsRequired";
  }
  if (
    config.rewards.some(
      (reward) => reward.type === "regex_match" && !validPattern(reward.pattern),
    )
  ) {
    return "studio.training.validation.grpoPatternRequired";
  }
  const group = batchSize * gradientAccumulation;
  if (
    !Number.isInteger(config.numGenerations) ||
    config.numGenerations < 2 ||
    group % config.numGenerations !== 0
  ) {
    return "studio.training.validation.grpoGroupSize";
  }
  if (config.maxCompletionLength >= contextLength) {
    return "studio.training.validation.grpoCompletionLength";
  }
  return null;
}
