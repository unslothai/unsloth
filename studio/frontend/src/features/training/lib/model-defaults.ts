// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import {
  FULL_FINETUNING_PRECISIONS,
  LORA_BASE_PRECISIONS,
  QAT_SCHEMES,
  type FullFinetuningPrecision,
  type LoraBasePrecision,
  type QatScheme,
} from "@/types/training";
import type { BackendModelConfig } from "../api/models-api";
import type { TrainingConfigState } from "../types/config";
import type { ModelDefaultsPatch } from "./model-defaults-edit-policy";

function toNumber(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    // Do not coerce blank strings to 0.
    const trimmed = value.trim();
    if (trimmed === "") return undefined;
    const parsed = Number(trimmed);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function toBoolean(value: unknown): boolean | undefined {
  if (typeof value === "boolean") return value;
  return undefined;
}

function toStringValue(value: unknown): string | undefined {
  if (typeof value === "string") return value;
  return undefined;
}

function toStringArray(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const result = [
    ...new Set(
      value.filter((item): item is string => typeof item === "string"),
    ),
  ];
  return result.length > 0 ? result : undefined;
}

// The spellings studio/backend/core/training/trainer.py accepts; a quoted "false" must mean no
// checkpointing.
const GRADIENT_CHECKPOINTING_ALIASES = new Map<
  string,
  TrainingConfigState["gradientCheckpointing"]
>([
  ["true", "true"],
  ["1", "true"],
  ["yes", "true"],
  ["false", "none"],
  ["0", "none"],
  ["no", "none"],
  ["none", "none"],
  ["off", "none"],
  ["unsloth", "unsloth"],
  ["mlx", "mlx"],
]);

function toGradientCheckpointing(
  value: unknown,
): TrainingConfigState["gradientCheckpointing"] | undefined {
  // Shipped YAML may decode this value as a boolean.
  if (typeof value === "boolean") return value ? "true" : "none";
  if (typeof value !== "string") return undefined;
  const resolved = GRADIENT_CHECKPOINTING_ALIASES.get(
    value.trim().toLowerCase(),
  );
  if (resolved === undefined) return undefined;
  // On Mac, map "unsloth" to "mlx" since Unsloth GC is GPU-only.
  if (
    resolved === "unsloth" &&
    usePlatformStore.getState().deviceType === "mac"
  ) {
    return "mlx";
  }
  return resolved;
}

// Muon recipes carry a Muon rate, 5x the AdamW rate they replace. MLX's Muon scales updates differently from
// Unsloth's CUDA Muon, so on a Mac a Muon recipe trains with AdamW 8-bit at the AdamW rate.
const MUON_RECIPE_LR_MULTIPLIER = 5;

function adamwRateForMuonRecipe(learningRate: number): number {
  return Number((learningRate / MUON_RECIPE_LR_MULTIPLIER).toPrecision(6));
}

export function recipeDefaultsForPlatform(patch: ModelDefaultsPatch): ModelDefaultsPatch {
  if (patch.optimizerType !== "muon" || usePlatformStore.getState().deviceType !== "mac") {
    return patch;
  }
  return {
    ...patch,
    optimizerType: "adamw_8bit",
    ...(patch.learningRate === undefined
      ? {}
      : { learningRate: adamwRateForMuonRecipe(patch.learningRate) }),
  };
}

// A duplicated run that kept a non-Muon optimizer takes the AdamW rate of a Muon recipe.
export function recipeAdapterRateForOptimizer(
  recipeOptimizer: string | undefined,
  recipeRate: number | null,
  optimizer: string,
): number | null {
  if (recipeRate === null || recipeOptimizer !== "muon" || optimizer === "muon" || optimizer === "muon_8bit") {
    return recipeRate;
  }
  return adamwRateForMuonRecipe(recipeRate);
}

export function mapBackendModelConfigToTrainingPatch(
  config?: BackendModelConfig | null,
): ModelDefaultsPatch {
  if (!config) return {};

  const patch: ModelDefaultsPatch = {};
  const training = config.training;
  const lora = config.lora;
  const logging = config.logging;

  const maxSeqLength = toNumber(training?.max_seq_length);
  if (maxSeqLength !== undefined) patch.contextLength = maxSeqLength;

  const numEpochs = toNumber(training?.num_epochs);
  if (numEpochs !== undefined) patch.epochs = numEpochs;

  const learningRate = toNumber(training?.learning_rate);
  if (learningRate !== undefined) patch.learningRate = learningRate;

  // Preserve explicit null ("derive it") versus an absent or invalid value.
  if (Object.hasOwn(training ?? {}, "embedding_learning_rate")) {
    const raw = training?.embedding_learning_rate;
    if (raw === null) {
      patch.embeddingLearningRate = null;
    } else {
      const embeddingLearningRate = toNumber(raw);
      if (embeddingLearningRate !== undefined) {
        patch.embeddingLearningRate = embeddingLearningRate;
      }
    }
  }

  const optim = toStringValue(training?.optim);
  if (optim !== undefined) patch.optimizerType = optim;

  const lrSchedulerType = toStringValue(training?.lr_scheduler_type);
  if (lrSchedulerType !== undefined) patch.lrSchedulerType = lrSchedulerType;

  const batchSize = toNumber(training?.batch_size);
  if (batchSize !== undefined) patch.batchSize = batchSize;

  const gradAccum = toNumber(training?.gradient_accumulation_steps);
  if (gradAccum !== undefined) patch.gradientAccumulation = gradAccum;

  const maxSteps = toNumber(training?.max_steps);
  if (maxSteps !== undefined) patch.maxSteps = maxSteps;

  const warmupSteps = toNumber(training?.warmup_steps);
  if (warmupSteps !== undefined) {
    patch.warmupSteps = warmupSteps;
  } else {
    // Shipped defaults (default.yaml among them) set warmup_ratio, not warmup_steps; ceil like
    // TrainingArguments.get_warmup_steps so a small ratio still warms up.
    const warmupRatio = toNumber(training?.warmup_ratio);
    if (warmupRatio !== undefined && maxSteps !== undefined && maxSteps > 0) {
      patch.warmupSteps = Math.ceil(warmupRatio * maxSteps);
    }
  }

  const saveSteps = toNumber(training?.save_steps);
  if (saveSteps !== undefined) patch.saveSteps = saveSteps;
  const saveTotalLimit = toNumber(training?.save_total_limit);
  if (saveTotalLimit !== undefined) patch.saveTotalLimit = saveTotalLimit;

  const evalSteps = toNumber(training?.eval_steps);
  if (evalSteps !== undefined) patch.evalSteps = evalSteps;

  const weightDecay = toNumber(training?.weight_decay);
  if (weightDecay !== undefined) patch.weightDecay = weightDecay;

  const randomSeed = toNumber(training?.random_seed);
  if (randomSeed !== undefined) patch.randomSeed = randomSeed;

  if (training?.offload_layers === "auto") patch.offloadLayers = "auto";
  else {
    const offloadLayers = toNumber(training?.offload_layers);
    if (offloadLayers !== undefined) patch.offloadLayers = offloadLayers;
  }
  if (Object.hasOwn(training ?? {}, "offload_vram_gb")) {
    const budget = toNumber(training?.offload_vram_gb);
    patch.offloadVramGb = budget !== undefined && budget > 0 ? budget : null;
  }
  if (Object.hasOwn(training ?? {}, "offload_vram_gb_per_device")) {
    // Exported keyed by GPU index; the request's list form is indexed the same way.
    const raw = training?.offload_vram_gb_per_device;
    const perDevice: Record<string, number | null> = {};
    for (const [index, value] of Object.entries(raw ?? {})) {
      const gb = toNumber(value);
      if (/^\d+$/.test(index) && gb !== undefined && gb > 0 && gb <= 4096) perDevice[index] = gb;
    }
    patch.offloadVramGbPerDevice = perDevice;
  }
  if (training?.prefetch_depth === "auto") patch.prefetchDepth = "auto";
  else {
    const depth = toNumber(training?.prefetch_depth);
    if (depth !== undefined && depth >= 1) patch.prefetchDepth = Math.min(8, Math.floor(depth));
  }

  const ggufInt8Base = String(training?.gguf_int8_base ?? "").trim().toLowerCase();
  if (ggufInt8Base === "auto" || ggufInt8Base === "on" || ggufInt8Base === "off") {
    patch.ggufInt8Base = ggufInt8Base;
  }

  const loraBasePrecision = String(training?.lora_base_precision ?? "").trim().toLowerCase();
  if ((LORA_BASE_PRECISIONS as readonly string[]).includes(loraBasePrecision)) {
    patch.loraBasePrecision = loraBasePrecision as LoraBasePrecision;
  }
  if (Object.hasOwn(training ?? {}, "qat_scheme")) {
    const qatScheme = String(training?.qat_scheme ?? "none").trim().toLowerCase();
    if ((QAT_SCHEMES as readonly string[]).includes(qatScheme)) {
      patch.qatScheme = qatScheme as QatScheme;
    }
  }
  const fullFinetuningPrecision = String(training?.full_finetuning_precision ?? "")
    .trim()
    .toLowerCase();
  if ((FULL_FINETUNING_PRECISIONS as readonly string[]).includes(fullFinetuningPrecision)) {
    patch.fullFinetuningPrecision = fullFinetuningPrecision as FullFinetuningPrecision;
  }
  if (
    (patch.loraBasePrecision && patch.loraBasePrecision !== "default") ||
    (patch.fullFinetuningPrecision && patch.fullFinetuningPrecision !== "default")
  ) {
    patch.qatScheme = "none";
  } else if (patch.qatScheme && patch.qatScheme !== "none") {
    patch.loraBasePrecision = "default";
    patch.fullFinetuningPrecision = "default";
  }
  const offloadOptimizerState = toBoolean(training?.offload_optimizer_state);
  if (offloadOptimizerState !== undefined) patch.offloadOptimizerState = offloadOptimizerState;
  const asyncCheckpoint = toBoolean(training?.async_checkpoint);
  if (asyncCheckpoint !== undefined) patch.asyncCheckpoint = asyncCheckpoint;

  // Only patch when the config carries the key; model-switch reset lives in setSelectedModel.
  if (Object.hasOwn(training ?? {}, "vision_image_size")) {
    const raw = training?.vision_image_size;
    if (raw == null) {
      patch.visionImageSize = null;
    } else {
      // Mirrors studio/backend/models/training.py:_check_vision_image_size bounds.
      const n = toNumber(raw);
      if (n !== undefined && Number.isInteger(n) && n >= 256 && n <= 2048) {
        patch.visionImageSize = n;
      } else {
        patch.visionImageSize = null;
      }
    }
  }

  const packing = toBoolean(training?.packing);
  if (packing !== undefined) patch.packing = packing;

  const trainOnCompletions = toBoolean(training?.train_on_completions);
  if (trainOnCompletions !== undefined) {
    patch.trainOnCompletions = trainOnCompletions;
  }

  const gradientCheckpointing = toGradientCheckpointing(
    training?.gradient_checkpointing,
  );
  if (gradientCheckpointing !== undefined) {
    patch.gradientCheckpointing = gradientCheckpointing;
  }

  const trustRemoteCode = toBoolean(training?.trust_remote_code);
  if (trustRemoteCode !== undefined) patch.trustRemoteCode = trustRemoteCode;

  const loraRank = toNumber(lora?.lora_r);
  if (loraRank !== undefined) patch.loraRank = loraRank;

  const loraAlpha = toNumber(lora?.lora_alpha);
  if (loraAlpha !== undefined) patch.loraAlpha = loraAlpha;

  const loraDropout = toNumber(lora?.lora_dropout);
  if (loraDropout !== undefined) patch.loraDropout = loraDropout;

  const targetModules = toStringArray(lora?.target_modules);
  if (targetModules !== undefined) patch.targetModules = targetModules;

  if (lora?.use_loftq === true) patch.loraVariant = "loftq";
  else if (lora?.use_rslora === true) patch.loraVariant = "rslora";
  else if (lora?.use_dora === true) patch.loraVariant = "dora";
  else if (lora) patch.loraVariant = "lora";

  const finetuneVisionLayers = toBoolean(lora?.finetune_vision_layers);
  if (finetuneVisionLayers !== undefined) {
    patch.finetuneVisionLayers = finetuneVisionLayers;
  }

  const finetuneLanguageLayers = toBoolean(lora?.finetune_language_layers);
  if (finetuneLanguageLayers !== undefined) {
    patch.finetuneLanguageLayers = finetuneLanguageLayers;
  }

  const finetuneAttentionModules = toBoolean(lora?.finetune_attention_modules);
  if (finetuneAttentionModules !== undefined) {
    patch.finetuneAttentionModules = finetuneAttentionModules;
  }

  const finetuneMLPModules = toBoolean(lora?.finetune_mlp_modules);
  if (finetuneMLPModules !== undefined) {
    patch.finetuneMLPModules = finetuneMLPModules;
  }

  const enableWandb = toBoolean(logging?.enable_wandb);
  if (enableWandb !== undefined) patch.enableWandb = enableWandb;

  const wandbProject = toStringValue(logging?.wandb_project);
  if (wandbProject !== undefined) patch.wandbProject = wandbProject;

  const enableTensorboard = toBoolean(logging?.enable_tensorboard);
  if (enableTensorboard !== undefined)
    patch.enableTensorboard = enableTensorboard;

  const tensorboardDir = toStringValue(logging?.tensorboard_dir);
  if (tensorboardDir !== undefined) patch.tensorboardDir = tensorboardDir;

  const logFrequency = toNumber(logging?.log_frequency);
  if (logFrequency !== undefined) patch.logFrequency = logFrequency;

  return patch;
}
