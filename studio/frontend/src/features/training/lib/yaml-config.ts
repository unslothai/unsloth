// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  GRPO_DEFAULT_REWARDS,
  GRPO_DEFAULT_SYSTEM_PROMPT,
  GRPO_FORMAT_WARMUP_MIN_CONTEXT,
  GRPO_FORMAT_WARMUP_STEPS,
  GRPO_REASONING_REWARDS,
  GRPO_REASONING_SYSTEM_PROMPT,
} from "@/config/training";
import {
  GRPO_VARIANTS,
  type GrpoPythonRewardIsolation,
  type GrpoRewardSelection,
  type GrpoVariant,
  type TrainingObjective,
} from "@/types/training";
import * as yaml from "js-yaml";
import type { BackendModelConfig } from "../api/models-api";
import type { TrainingConfigState } from "../types/config";
import { drafterRequestFrom } from "./drafter-config";
import { grpoRequestFrom } from "./grpo-config";
import { preferenceRequestFrom } from "./preference-config";
import { effectiveTrainingObjective } from "./rl-roles";

const EXPECTED_TOP_KEYS = new Set([
  "training",
  "lora",
  "logging",
  "inference",
  "rl",
]);
const RL_OBJECTIVES = ["dpo", "orpo", "grpo"] as const;

export function parseYamlConfig(text: string): BackendModelConfig {
  const parsed = yaml.load(text);
  if (parsed == null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(
      "Invalid config: expected a YAML mapping with training/lora/logging sections",
    );
  }

  const raw = parsed as Record<string, unknown>;
  const unknownKeys = Object.keys(raw).filter((k) => !EXPECTED_TOP_KEYS.has(k));
  if (unknownKeys.length > 0) {
    console.warn("Ignored unknown YAML keys:", unknownKeys.join(", "));
  }

  // Import is authoritative: a missing key forces vision_image_size = null.
  const rawTraining = raw.training;
  const isPlainTrainingObject =
    rawTraining != null &&
    typeof rawTraining === "object" &&
    !Array.isArray(rawTraining);
  let trainingObj: Record<string, unknown>;
  if (isPlainTrainingObject) {
    trainingObj = { ...(rawTraining as Record<string, unknown>) };
    if (!Object.hasOwn(trainingObj, "vision_image_size")) {
      trainingObj.vision_image_size = null;
    }
  } else {
    trainingObj = { vision_image_size: null };
  }

  return {
    training: trainingObj as BackendModelConfig["training"],
    lora: (raw.lora ?? undefined) as BackendModelConfig["lora"],
    logging: (raw.logging ?? undefined) as BackendModelConfig["logging"],
  };
}

export function serializeConfigToYaml(
  state: TrainingConfigState,
  includeVisionFields: boolean,
  includeVisionImageSize: boolean = includeVisionFields,
): string {
  const lora: Record<string, unknown> = {
    lora_r: state.loraRank,
    lora_alpha: state.loraAlpha,
    lora_dropout: state.loraDropout,
    target_modules: state.targetModules,
    use_rslora: state.loraVariant === "rslora",
    use_loftq: state.loraVariant === "loftq",
    use_dora: state.loraVariant === "dora",
    use_pissa: state.loraVariant === "pissa",
    loraplus_lr_ratio: state.loraPlusRatio,
  };

  if (includeVisionFields) {
    lora.finetune_vision_layers = state.finetuneVisionLayers;
    lora.finetune_language_layers = state.finetuneLanguageLayers;
    lora.finetune_attention_modules = state.finetuneAttentionModules;
    lora.finetune_mlp_modules = state.finetuneMLPModules;
  }

  const training: Record<string, unknown> = {
    max_seq_length: state.contextLength,
    num_epochs: state.epochs,
    learning_rate: state.learningRate,
    embedding_learning_rate: state.embeddingLearningRate,
    batch_size: state.batchSize,
    gradient_accumulation_steps: state.gradientAccumulation,
    warmup_steps: state.warmupSteps,
    max_steps: state.maxSteps,
    save_steps: state.saveSteps,
    save_total_limit: state.saveTotalLimit,
    eval_steps: state.evalSteps,
    early_stopping_patience: state.earlyStoppingPatience,
    weight_decay: state.weightDecay,
    random_seed: state.randomSeed,
    packing: state.packing,
    train_on_completions: state.trainOnCompletions,
    gradient_checkpointing: state.gradientCheckpointing,
    offload_layers: state.offloadLayers,
    offload_vram_gb: state.offloadVramGb,
    offload_vram_gb_per_device: state.offloadVramGbPerDevice,
    prefetch_depth: state.prefetchDepth,
    offload_expert_lora_lower_rank: state.offloadExpertLoraLowerRank,
    gguf_int8_base: state.ggufInt8Base,
    lora_base_precision: state.loraBasePrecision,
    qat_scheme: state.qatScheme === "none" ? null : state.qatScheme,
    // Always written: imports patch only named keys, so an omitted 0 would keep a loaded-over weight.
    qat_distill: state.qatDistill,
    full_finetuning_precision: state.fullFinetuningPrecision,
    offload_optimizer_state: state.offloadOptimizerState,
    async_checkpoint: state.asyncCheckpoint,
    optim: state.optimizerType,
    lr_scheduler_type: state.lrSchedulerType,
  };
  // Only when on, so a file exported without the feature reads exactly as before.
  if (state.drafterEnabled) {
    training.drafter = drafterRequestFrom(state);
  }
  if (state.trainingMethod === "grpo") {
    training.grpo = grpoRequestFrom(state.grpo);
  }
  if (state.trainingMethod === "preference") {
    training.preference_method = state.preference.method;
    training.preference = preferenceRequestFrom(state.preference);
  }

  if (includeVisionImageSize) {
    training.vision_image_size = state.visionImageSize;
  }

  const config: Record<string, unknown> = {
    training,
    lora,
    // Include every non-secret logging field read by parseYamlConfig.
    logging: {
      enable_wandb: state.enableWandb,
      wandb_project: state.wandbProject,
      enable_tensorboard: state.enableTensorboard,
      tensorboard_dir: state.tensorboardDir,
      log_frequency: state.logFrequency,
    },
  };

  // What the run would train: a model that forces SFT exports no RL section.
  const objective = effectiveTrainingObjective(state);
  if (objective !== "sft") {
    config.rl = {
      objective,
      beta: state.rlBeta,
      max_prompt_length: state.rlMaxPromptLength,
      ...(objective === "grpo"
        ? {
            variant: state.grpoVariant,
            num_generations: state.grpoNumGenerations,
            max_completion_length: state.grpoMaxCompletionLength,
            temperature: state.grpoTemperature,
            epsilon_high: state.grpoEpsilonHigh,
            mask_truncated_completions: state.grpoMaskTruncatedCompletions,
            reasoning_format: state.grpoReasoningFormat,
            format_warmup_steps: state.grpoFormatWarmupSteps,
            python_reward_isolation: state.grpoPythonRewardIsolation,
            enable_thinking: state.grpoEnableThinking,
            system_prompt: state.grpoSystemPrompt,
            rewards: state.grpoRewards,
          }
        : {}),
    };
  }

  return yaml.dump(config, { lineWidth: -1, noRefs: true });
}

export interface YamlRlSettings {
  trainingObjective: TrainingObjective;
  rlBeta?: number | null;
  rlMaxPromptLength?: number | null;
  grpoVariant?: GrpoVariant;
  grpoNumGenerations?: number;
  grpoMaxCompletionLength?: number | null;
  grpoTemperature?: number;
  grpoEpsilonHigh?: number | null;
  grpoMaskTruncatedCompletions?: boolean;
  grpoReasoningFormat?: boolean;
  grpoFormatWarmupSteps?: number;
  grpoPythonRewardIsolation?: GrpoPythonRewardIsolation;
  grpoEnableThinking?: boolean;
  grpoSystemPrompt?: string;
  grpoRewards?: GrpoRewardSelection[];
}

const isNum = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);
const numOrNull = (v: unknown): number | null | undefined =>
  v === null ? null : isNum(v) ? v : undefined;

/** Objective and RL settings from a saved YAML (no rl section = SFT; mistyped fields dropped). */
/** `currentContext` stands in for a file that leaves the context out, which keeps the store's. */
export function parseYamlRlSettings(
  text: string,
  currentContext?: number,
): YamlRlSettings {
  const parsed = yaml.load(text) as Record<string, unknown> | null;
  const training = parsed?.training as Record<string, unknown> | undefined;
  return parseRlSection(
    parsed?.rl,
    training?.max_seq_length ?? currentContext,
    false,
  );
}

/** A saved run's objective, `rl_settings` and `reward_specs`. */
export function parseRunConfigRlSettings(
  config: Record<string, unknown>,
): YamlRlSettings {
  const settings = config.rl_settings;
  return parseRlSection(
    {
      ...(settings !== null && typeof settings === "object" ? settings : {}),
      objective: config.objective,
      rewards: config.reward_specs,
    },
    config.max_seq_length,
  );
}

// An imported file may raise Python reward isolation to "required", never lower it to "auto".
function parseRlSection(
  rl: unknown,
  context?: unknown,
  allowAutoIsolation = true,
): YamlRlSettings {
  if (rl == null || typeof rl !== "object" || Array.isArray(rl)) {
    return { trainingObjective: "sft" };
  }
  const r = rl as Record<string, unknown>;
  const objective = RL_OBJECTIVES.find((o) => o === r.objective);
  if (!objective) {
    return { trainingObjective: "sft" };
  }
  const out: YamlRlSettings = { trainingObjective: objective };
  const set = <K extends keyof YamlRlSettings>(
    key: K,
    value: YamlRlSettings[K] | undefined,
  ) => {
    if (value !== undefined) {
      out[key] = value;
    }
  };
  // Out-of-range values are dropped, matching the backend's TrainingStartRequest bounds.
  const inRange = (v: unknown, lo: number, hi: number, loOpen = false) => {
    const n = numOrNull(v);
    return n == null || (n <= hi && (loOpen ? n > lo : n >= lo))
      ? n
      : undefined;
  };
  // DPO/ORPO refuse beta 0 at Start (TrainingStartRequest); GRPO's KL coefficient may be 0.
  set("rlBeta", inRange(r.beta, 0, 10, objective !== "grpo"));
  const intInRange = (v: unknown, lo: number, hi: number) => {
    const n = inRange(v, lo, hi);
    return n == null || Number.isInteger(n) ? n : undefined;
  };
  set("rlMaxPromptLength", intInRange(r.max_prompt_length, 16, Infinity));
  if (objective !== "grpo") {
    return out;
  }
  set(
    "grpoVariant",
    GRPO_VARIANTS.find((v) => v === r.variant),
  );
  set("grpoNumGenerations", intInRange(r.num_generations, 2, 16) ?? undefined);
  set(
    "grpoMaxCompletionLength",
    intInRange(r.max_completion_length, 16, Infinity),
  );
  set(
    "grpoTemperature",
    isNum(r.temperature) && r.temperature > 0 && r.temperature <= 2
      ? r.temperature
      : undefined,
  );
  set("grpoEpsilonHigh", inRange(r.epsilon_high, 0, 1, true));
  if (typeof r.reasoning_format === "boolean") {
    out.grpoReasoningFormat = r.reasoning_format;
  }
  set(
    "grpoFormatWarmupSteps",
    // The backend's range: anything else would only fail at Start.
    intInRange(r.format_warmup_steps, 0, 1000) ?? undefined,
  );
  // An omitted count gets the backend's default, not the store's 0, when the context is known
  // to fit it; a written 0 stays.
  if (
    out.grpoReasoningFormat === true &&
    out.grpoFormatWarmupSteps === undefined &&
    isNum(context) &&
    context >= GRPO_FORMAT_WARMUP_MIN_CONTEXT
  ) {
    out.grpoFormatWarmupSteps = GRPO_FORMAT_WARMUP_STEPS;
  }
  if (typeof r.mask_truncated_completions === "boolean") {
    out.grpoMaskTruncatedCompletions = r.mask_truncated_completions;
  }
  if (
    r.python_reward_isolation === "required" ||
    (allowAutoIsolation && r.python_reward_isolation === "auto")
  ) {
    out.grpoPythonRewardIsolation = r.python_reward_isolation;
  }
  if (typeof r.enable_thinking === "boolean") {
    out.grpoEnableThinking = r.enable_thinking;
  }
  if (typeof r.system_prompt === "string") {
    out.grpoSystemPrompt = r.system_prompt;
  } else if (r.system_prompt === null) {
    out.grpoSystemPrompt = "";
  }
  if (Array.isArray(r.rewards)) {
    // The backend takes each reward once, so a repeated name keeps its first entry.
    const seen = new Set<string>();
    out.grpoRewards = r.rewards.flatMap((item) => {
      const x = item as Record<string, unknown> | null;
      if (!x || typeof x.name !== "string" || !x.name || seen.has(x.name)) {
        return [];
      }
      seen.add(x.name);
      const weight =
        isNum(x.weight) && x.weight >= -10 && x.weight <= 10 ? x.weight : 1;
      return [{ name: x.name, weight }];
    });
  }
  // A config that names the format but not its prompt or rewards gets that format's, not
  // whatever the store had.
  if (out.grpoReasoningFormat !== undefined) {
    const reasoning = out.grpoReasoningFormat;
    out.grpoSystemPrompt ??= reasoning
      ? GRPO_REASONING_SYSTEM_PROMPT
      : GRPO_DEFAULT_SYSTEM_PROMPT;
    out.grpoRewards ??= (
      reasoning ? GRPO_REASONING_REWARDS : GRPO_DEFAULT_REWARDS
    ).map((r) => ({ ...r }));
  }
  return out;
}
