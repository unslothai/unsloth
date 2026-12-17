// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DEFAULT_GRPO_CONFIG,
  GRPO_REWARD_TYPES,
  type GrpoConfig,
  type GrpoLossType,
  type GrpoReward,
  type GrpoRewardOptions,
} from "@/config/training";
import type { TranslationKey } from "@/i18n";
import type { GrpoRewardRequest, GrpoTrainingRequest } from "../types/api";

function blankToNull(value: string): string | null {
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function rewardRequest(reward: GrpoReward): GrpoRewardRequest {
  const out: GrpoRewardRequest = {
    ...reward.options,
    type: reward.type,
    weight: reward.weight,
  };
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
    ...(config.maxPromptLength != null
      ? { max_prompt_length: config.maxPromptLength }
      : {}),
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

// Presence only: the backend compiles Python syntax (`(?P<name>...)`, `(?i)`) that JavaScript rejects.
function validPattern(pattern: string | undefined): boolean {
  return Boolean(pattern?.trim());
}

const LOSS_TYPES: readonly GrpoLossType[] = ["grpo", "bnpo", "dr_grpo", "dapo"];

function finite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function text(value: unknown): string {
  return typeof value === "string" ? value : "";
}

const EXTRACT_MODES: readonly NonNullable<GrpoRewardOptions["extract"]>[] = [
  "auto", "full", "xml_answer", "boxed", "hash", "last_line", "last_number",
];

function optionsFrom(v: Record<string, unknown>): GrpoRewardOptions | undefined {
  const options: GrpoRewardOptions = {};
  const extract = EXTRACT_MODES.find((mode) => mode === v.extract);
  if (extract) options.extract = extract;
  if (typeof v.case_sensitive === "boolean") options.case_sensitive = v.case_sensitive;
  if (typeof v.full_match === "boolean") options.full_match = v.full_match;
  if (typeof v.think_tag === "string") options.think_tag = v.think_tag;
  if (typeof v.answer_tag === "string" || v.answer_tag === null) {
    options.answer_tag = v.answer_tag;
  }
  return Object.keys(options).length ? options : undefined;
}

function rewardFrom(value: unknown): GrpoReward | null {
  if (typeof value !== "object" || value === null) return null;
  const v = value as Record<string, unknown>;
  const type = GRPO_REWARD_TYPES.find((t) => t === v.type);
  if (!type) return null;
  const reward: GrpoReward = { type, weight: finite(v.weight) ?? 1 };
  if (type === "regex_match") reward.pattern = text(v.pattern);
  const tolerance = finite(v.tolerance);
  if (type === "numeric_match" && tolerance != null) reward.tolerance = tolerance;
  const targetChars = finite(v.target_chars);
  if (type === "length_penalty" && targetChars != null) {
    reward.targetChars = targetChars;
  }
  const options = optionsFrom(v);
  if (options) reward.options = options;
  return reward;
}

/** The inverse of grpoRequestFrom, for a saved run or an imported YAML; unknown fields keep defaults. */
export function grpoConfigFrom(value: unknown): GrpoConfig {
  if (typeof value !== "object" || value === null) {
    return { ...DEFAULT_GRPO_CONFIG };
  }
  const v = value as Record<string, unknown>;
  const rewards = Array.isArray(v.rewards)
    ? v.rewards.map(rewardFrom).filter((r): r is GrpoReward => r !== null)
    : [];
  const lossType = LOSS_TYPES.find((t) => t === v.loss_type) ?? null;
  const maxPromptLength = finite(v.max_prompt_length);
  return {
    ...(maxPromptLength != null ? { maxPromptLength } : {}),
    promptColumn: text(v.prompt_column),
    answerColumn: text(v.answer_column),
    systemPrompt: text(v.system_prompt),
    numGenerations:
      finite(v.num_generations) ?? DEFAULT_GRPO_CONFIG.numGenerations,
    maxCompletionLength:
      finite(v.max_completion_length) ??
      DEFAULT_GRPO_CONFIG.maxCompletionLength,
    temperature: finite(v.temperature) ?? DEFAULT_GRPO_CONFIG.temperature,
    beta: finite(v.beta),
    lossType,
    useVllm: v.use_vllm === true,
    vllmGpuMemoryUtilization: finite(v.vllm_gpu_memory_utilization),
    importanceSamplingCorrection:
      typeof v.importance_sampling_correction === "boolean"
        ? v.importance_sampling_correction
        : null,
    rewards: rewards.length ? rewards : [...DEFAULT_GRPO_CONFIG.rewards],
  };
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
