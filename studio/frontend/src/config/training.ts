// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  FullFinetuningPrecision,
  GgufInt8Base,
  LoraBasePrecision,
  ModelType,
  QatScheme,
} from "@/types/training";
import type { PipelineType } from "@huggingface/hub";
export const CONTEXT_LENGTHS = [
  512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144,
];

export const TARGET_MODULES = [
  "q_proj",
  "k_proj",
  "v_proj",
  "o_proj",
  "gate_proj",
  "up_proj",
  "down_proj",
];

export const CPT_EMBEDDING_MODULES = ["embed_tokens", "lm_head"] as const;

export const CPT_TARGET_MODULES = [...TARGET_MODULES, ...CPT_EMBEDDING_MODULES];

const CPT_UI_TARGET_MODULES = ["all-linear", ...CPT_TARGET_MODULES] as const;

export function isCptAllLinearTargetModules(
  targetModules: readonly string[],
): boolean {
  const loraTargetModules = targetModules.filter(
    (module) =>
      !CPT_EMBEDDING_MODULES.some(
        (embeddingModule) => embeddingModule === module,
      ),
  );
  return (
    loraTargetModules.length === 1 && loraTargetModules[0] === "all-linear"
  );
}

export function resolveCptTargetModules(
  currentTargetModules: readonly string[],
): string[] {
  if (isCptAllLinearTargetModules(currentTargetModules)) {
    return ["all-linear", ...CPT_EMBEDDING_MODULES];
  }
  return [...CPT_TARGET_MODULES];
}

export function getCptUiTargetModules(): readonly string[] {
  return CPT_UI_TARGET_MODULES;
}

/** all-linear is a chip outside CPT too: model defaults (Qwen3-VL, Qwen3.5, LFM2, ...) ship it. */
const UI_TARGET_MODULES = ["all-linear", ...TARGET_MODULES] as const;

export function getUiTargetModules(isCpt: boolean): readonly string[] {
  return isCpt ? CPT_UI_TARGET_MODULES : UI_TARGET_MODULES;
}

export function isCptTargetModuleActive(
  targetModules: readonly string[],
  module: string,
): boolean {
  return module === "all-linear"
    ? isCptAllLinearTargetModules(targetModules)
    : targetModules.includes(module);
}

export function toggleCptTargetModule(
  targetModules: readonly string[],
  module: string,
): string[] {
  if (
    CPT_EMBEDDING_MODULES.some((embeddingModule) => embeddingModule === module)
  ) {
    return targetModules.includes(module)
      ? targetModules.filter((candidate) => candidate !== module)
      : [...targetModules, module];
  }

  if (module === "all-linear") {
    const embeddingModules = targetModules.filter((candidate) =>
      CPT_EMBEDDING_MODULES.some(
        (embeddingModule) => embeddingModule === candidate,
      ),
    );
    return isCptAllLinearTargetModules(targetModules)
      ? [...TARGET_MODULES, ...embeddingModules]
      : ["all-linear", ...embeddingModules];
  }

  const namedTargetModules = targetModules.filter(
    (candidate) => candidate !== "all-linear",
  );
  return targetModules.includes(module)
    ? namedTargetModules.filter((candidate) => candidate !== module)
    : [...namedTargetModules, module];
}

export const OPTIMIZER_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "adamw_8bit", label: "AdamW 8-bit" },
  { value: "paged_adamw_8bit", label: "Paged AdamW 8-bit" },
  // Same optimizer as adamw_8bit (Unsloth's 8-bit kernels, with or without bitsandbytes).
  { value: "adamw_bnb_8bit", label: "AdamW 8-bit (adamw_bnb_8bit)" },
  { value: "paged_adamw_32bit", label: "Paged AdamW 32-bit" },
  { value: "adamw_torch", label: "AdamW (PyTorch)" },
  { value: "adamw_torch_fused", label: "AdamW (PyTorch Fused)" },
  { value: "adamw_torch_8bit", label: "AdamW 8-bit (torchao)" },
  { value: "adamw_4bit_unsloth", label: "AdamW 4-bit (Unsloth)" },
  { value: "lion_8bit", label: "Lion 8-bit" },
  { value: "paged_lion_8bit", label: "Paged Lion 8-bit" },
  { value: "ademamix_8bit", label: "AdEMAMix 8-bit" },
  { value: "paged_ademamix_8bit", label: "Paged AdEMAMix 8-bit" },
  { value: "muon", label: "Muon" },
  { value: "muon_8bit", label: "Muon 8-bit" },
];

// Must match SUPPORTED_MLX_OPTIMIZERS in unsloth-zoo's mlx/trainer.py.
export const MLX_OPTIMIZER_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "adamw", label: "AdamW" },
  { value: "adam", label: "Adam" },
  { value: "lion", label: "Lion" },
  { value: "muon", label: "Muon" },
  { value: "sgd", label: "SGD" },
  { value: "adafactor", label: "Adafactor" },
];

export const LR_SCHEDULER_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
}> = [
  { value: "linear", label: "Linear" },
  { value: "cosine", label: "Cosine" },
  { value: "constant_with_warmup", label: "Constant + warmup" },
  { value: "constant", label: "Constant" },
];

/** Method-aware LR defaults; mirrored in studio/backend/assets/configs/. */
export const LR_DEFAULT_LORA = 2e-4;
export const LR_DEFAULT_FULL = 2e-5;
export const LR_DEFAULT_CPT = 5e-5;
export const LR_DEFAULT_DECISION_FULL = 2.5e-5;
/** GRPO policy updates (Unsloth's GRPO notebooks); the SFT default is far too high for them. */
export const LR_DEFAULT_GRPO = 5e-6;
/** DPO / ORPO / KTO (Unsloth's preference notebooks train at 5e-6 to 8e-6). */
export const LR_DEFAULT_PREFERENCE = 5e-6;

export const PREFERENCE_METHODS = ["dpo", "orpo", "kto"] as const;
export type PreferenceMethod = (typeof PREFERENCE_METHODS)[number];
export type DpoLossType = "sigmoid" | "ipo" | "hinge";
export type KtoLossType = "kto" | "apo_zero_unpaired";
export type PreferenceLossType = DpoLossType | KtoLossType;

/** Blank columns auto-detect; null numbers keep TRL's defaults. */
export interface PreferenceConfig {
  method: PreferenceMethod;
  promptColumn: string;
  chosenColumn: string;
  rejectedColumn: string;
  /** KTO only. */
  completionColumn: string;
  /** KTO only. */
  labelColumn: string;
  systemPrompt: string;
  beta: number | null;
  lossType: PreferenceLossType | null;
  desirableWeight: number | null;
  undesirableWeight: number | null;
  maxPromptLength?: number;
}

export const DEFAULT_PREFERENCE_CONFIG: PreferenceConfig = {
  method: "dpo",
  promptColumn: "",
  chosenColumn: "",
  rejectedColumn: "",
  completionColumn: "",
  labelColumn: "",
  systemPrompt: "",
  beta: null,
  lossType: null,
  desirableWeight: null,
  undesirableWeight: null,
};

export const GRPO_REWARD_TYPES = [
  "numeric_match",
  "exact_match",
  "xml_format",
  "regex_match",
  "length_penalty",
] as const;
export type GrpoRewardType = (typeof GRPO_REWARD_TYPES)[number];

export interface GrpoReward {
  type: GrpoRewardType;
  weight: number;
  /** regex_match only. */
  pattern?: string;
  /** numeric_match only: absolute tolerance. */
  tolerance?: number;
  /** length_penalty only. */
  targetChars?: number;
  /** Request fields the UI has no control for (API runs, YAML), sent back unchanged. */
  options?: GrpoRewardOptions;
}

export interface GrpoRewardOptions {
  extract?: "auto" | "full" | "xml_answer" | "boxed" | "hash" | "last_line" | "last_number";
  case_sensitive?: boolean;
  full_match?: boolean;
  think_tag?: string;
  answer_tag?: string | null;
}

export type GrpoLossType = "grpo" | "bnpo" | "dr_grpo" | "dapo";

/** Optional fields left null keep Unsloth's GRPO defaults. */
export interface GrpoConfig {
  promptColumn: string;
  answerColumn: string;
  systemPrompt: string;
  numGenerations: number;
  maxCompletionLength: number;
  /** No UI control; kept so a restored run keeps its prompt budget. */
  maxPromptLength?: number | null;
  temperature: number;
  beta: number | null;
  lossType: GrpoLossType | null;
  useVllm: boolean;
  vllmGpuMemoryUtilization: number | null;
  importanceSamplingCorrection: boolean | null;
  rewards: GrpoReward[];
}

export const DEFAULT_GRPO_CONFIG: GrpoConfig = {
  promptColumn: "",
  answerColumn: "",
  systemPrompt: "",
  numGenerations: 4,
  maxCompletionLength: 256,
  temperature: 1,
  beta: null,
  lossType: null,
  useVllm: false,
  vllmGpuMemoryUtilization: null,
  importanceSamplingCorrection: null,
  rewards: [
    { type: "numeric_match", weight: 2 },
    { type: "xml_format", weight: 0.5 },
  ],
};

// Also the advanced-settings summary's "unchanged" reference while CPT is selected.
export const CPT_LORA_HYPERPARAMS = {
  loraRank: 128,
  loraAlpha: 32,
  loraVariant: "rslora",
} as const;

// The answer format every Unsloth GRPO notebook puts in the system prompt; the default rewards grade it.
export const GRPO_DEFAULT_SYSTEM_PROMPT =
  "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>";

// Matches SYSTEM_PROMPT in studio/backend/core/training/rl_format.py (Qwen3 (4B) GRPO notebook).
// The notebooks' pre fine-tune length; the backend's WARMUP_MIN_SEQ_LENGTH is the context floor.
export const GRPO_FORMAT_WARMUP_STEPS = 100;
export const GRPO_FORMAT_WARMUP_MIN_CONTEXT = 2048;

/** True when a LoRA run's KL term would pull back toward the model before the warm-up: its
 * reference is the adapter switched off, which the warm-up never touched. */
export function grpoWarmupFightsKl(config: {
  grpoReasoningFormat: boolean;
  grpoFormatWarmupSteps: number;
  rlBeta: number | null;
  trainingMethod: string;
}): boolean {
  return (
    config.grpoReasoningFormat &&
    config.grpoFormatWarmupSteps > 0 &&
    (config.rlBeta ?? 0) > 0 &&
    config.trainingMethod !== "full"
  );
}

/** Matches warmup_completion_floor in rl_format.py: its answers fit half the context. */
export function grpoWarmupCompletionFloor(contextLength: number): number {
  return Math.floor(Math.max(contextLength || 2048, 64) / 2);
}

export const GRPO_REASONING_SYSTEM_PROMPT =
  "You are given a problem.\nThink about the problem and provide your working out.\nPlace it between <start_working_out> and <end_working_out>.\nThen, provide your solution between <SOLUTION></SOLUTION>";

export const GRPO_DEFAULT_REWARDS = [
  { name: "strict-xml-format", weight: 1 },
  { name: "exact-answer", weight: 1 },
];

export const GRPO_REASONING_REWARDS = [
  { name: "solution-format", weight: 1 },
  { name: "solution-numeric", weight: 1 },
];

// Kept out of DEFAULT_HYPERPARAMS so the advanced-settings summary does not count them.
export const DEFAULT_RL_SETTINGS = {
  trainingObjective: "sft" as import("@/types/training").TrainingObjective,
  rlBeta: null as number | null,
  rlMaxPromptLength: null as number | null,
  rlRoleMapping: {} as Record<string, string>,
  grpoNumGenerations: 4,
  grpoMaxCompletionLength: null as number | null,
  grpoTemperature: 1.0,
  grpoSystemPrompt: GRPO_DEFAULT_SYSTEM_PROMPT,
  grpoEnableThinking: false,
  grpoVariant: "dapo" as import("@/types/training").GrpoVariant,
  grpoMaskTruncatedCompletions: false,
  grpoEpsilonHigh: null as number | null,
  grpoReasoningFormat: false,
  grpoFormatWarmupSteps: 0,
  grpoPythonRewardIsolation:
    "required" as import("@/types/training").GrpoPythonRewardIsolation,
  grpoRewards: [
    ...GRPO_DEFAULT_REWARDS,
  ] as import("@/types/training").GrpoRewardSelection[],
};

// Learning rates the TRL notebooks use for each objective; SFT keeps the method default.
export const RL_LEARNING_RATES = { dpo: 5e-6, orpo: 8e-6, grpo: 5e-6 } as const;

export const DEFAULT_HYPERPARAMS = {
  epochs: 3,
  contextLength: 2048,
  visionImageSize: null as number | null,
  learningRate: LR_DEFAULT_LORA,
  // null = let backend auto-compute (lr/10 per Unsloth CPT recipe). Only used by CPT.
  embeddingLearningRate: null as number | null,
  optimizerType: "adamw_8bit",
  lrSchedulerType: "linear",
  loraRank: 16,
  loraAlpha: 32,
  loraDropout: 0,
  loraVariant: "lora" as const,
  loraPlusRatio: null as number | null,
  batchSize: 4,
  gradientAccumulation: 8,
  weightDecay: 0.001,
  warmupSteps: 5,
  maxSteps: 60,
  saveSteps: 0,
  saveTotalLimit: 2,
  evalSteps: 0.0,
  earlyStoppingPatience: 0,
  drafterEnabled: false,
  drafterStrategy: "auto" as const,
  drafterDataSource: "dataset" as const,
  drafterMaxExamples: 2000,
  drafterEpochs: 1,
  drafterLearningRate: null as number | null,
  drafterDraftSteps: 3,
  packing: true,
  trainOnCompletions: true,
  gradientCheckpointing: "unsloth" as const,
  ggufInt8Base: "auto" as GgufInt8Base,
  loraBasePrecision: "default" as LoraBasePrecision,
  qatScheme: "none" as QatScheme,
  qatDistill: 0,
  fullFinetuningPrecision: "default" as FullFinetuningPrecision,
  offloadOptimizerState: false,
  asyncCheckpoint: false,
  // Auto swaps nothing when the model fits; off lets Windows silently spill an oversized run into RAM.
  offloadLayers: "auto" as number | "auto",
  offloadVramGb: null as number | null,
  offloadVramGbPerDevice: {} as Record<string, number | null>,
  offloadExpertLoraLowerRank: false,
  prefetchDepth: 2 as number | "auto",
  randomSeed: 3407,
  enableWandb: false,
  wandbToken: "",
  wandbProject: "llm-finetuning",
  enableTensorboard: false,
  tensorboardDir: "runs",
  logFrequency: 10,
  trustRemoteCode: false,
  finetuneVisionLayers: true,
  finetuneLanguageLayers: true,
  finetuneAttentionModules: true,
  finetuneMLPModules: true,
  targetModules: TARGET_MODULES,
  s3Config: null as import("@/types/training").S3Config | null,
};

export const MODEL_TYPE_TO_HF_TASKS: Record<
  ModelType,
  readonly PipelineType[]
> = {
  text: ["text-generation"],
  vision: [
    "image-text-to-text",
    "visual-question-answering",
    "document-question-answering",
    "image-to-text",
    "any-to-any",
  ],
  audio: [
    "text-to-speech",
    "automatic-speech-recognition",
    "audio-text-to-text",
    "text-to-audio",
  ],
  embeddings: ["feature-extraction"],
  decision: ["text-classification"],
};

export const PRIORITY_TRAINING_MODELS: readonly string[] = [
  "unsloth/gemma-4-E2B-it",
  "unsloth/gemma-4-E4B-it",
  "unsloth/gemma-4-31B-it",
  "unsloth/gemma-4-26B-A4B-it",
  "unsloth/Qwen3.5-2B",
  "unsloth/Qwen3.5-9B",
  "unsloth/gpt-oss-20b",
  "unsloth/NVIDIA-Nemotron-3-Nano-4B",
  "unsloth/Qwen3-0.6B",
  "unsloth/gemma-3-4b-it",
  "unsloth/embeddinggemma-300m",
  "convaiinnovations/laya",
  "unsloth/orpheus-3b-0.1-ft",
  "unsloth/Llama-3.1-8B-Instruct",
  "unsloth/Llama-3.2-3B-Instruct",
];

const LAYA_TRAINING_MODEL = "convaiinnovations/laya";
const CLEF_OMNI_MLX_TRAINING_MODEL = "mlx-community/clef-omni-8bit";

/** The pinned models for a device: Clef Omni trains only through MLX, so only a Mac lists it. */
export function priorityTrainingModels(
  deviceType?: string | null,
): readonly string[] {
  return deviceType === "mac"
    ? PRIORITY_TRAINING_MODELS.flatMap((id) =>
        id === LAYA_TRAINING_MODEL ? [id, CLEF_OMNI_MLX_TRAINING_MODEL] : [id],
      )
    : PRIORITY_TRAINING_MODELS;
}

/** Pin priority models to the top of a list of model IDs, preserving their defined order. */
export function applyPriorityOrdering(
  ids: string[],
  deviceType?: string | null,
): string[] {
  const idSet = new Set(ids);
  const pinned = priorityTrainingModels(deviceType).filter((id) =>
    idSet.has(id),
  );
  const pinnedSet = new Set(pinned);
  const rest = ids.filter((id) => !pinnedSet.has(id));
  return [...pinned, ...rest];
}
