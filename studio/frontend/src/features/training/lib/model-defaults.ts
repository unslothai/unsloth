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

// Mirrors trainer.py's spellings; a quoted "false" must mean no checkpointing.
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
  // Unsloth GC is GPU-only, so Mac uses mlx.
  if (
    resolved === "unsloth" &&
    usePlatformStore.getState().deviceType === "mac"
  ) {
    return "mlx";
  }
  return resolved;
}

/** Steps win over a ratio, as in a run; a config that names neither changes nothing. */
export function warmupRatioPatch(
  training: BackendModelConfig["training"],
): Partial<Pick<TrainingConfigState, "warmupRatio">> {
  if (toNumber(training?.warmup_steps) !== undefined) {
    return { warmupRatio: null };
  }
  const warmupRatio = toNumber(training?.warmup_ratio);
  return warmupRatio === undefined ? {} : { warmupRatio };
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

  // Explicit null means derive it, unlike an absent value.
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
    // Shipped defaults set warmup_ratio; ceil like TrainingArguments.get_warmup_steps.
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
    // Keyed by GPU index; the request's list form is indexed the same way.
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
  if (Object.hasOwn(training ?? {}, "qat_distill")) {
    const qatDistill = training?.qat_distill == null ? 0 : toNumber(training.qat_distill);
    if (qatDistill !== undefined && qatDistill >= 0 && qatDistill <= 1) {
      patch.qatDistill = qatDistill;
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
  const offloadExpertLoraLowerRank = toBoolean(training?.offload_expert_lora_lower_rank);
  if (offloadExpertLoraLowerRank !== undefined) {
    patch.offloadExpertLoraLowerRank = offloadExpertLoraLowerRank;
  }
  const offloadOptimizerState = toBoolean(training?.offload_optimizer_state);
  if (offloadOptimizerState !== undefined) patch.offloadOptimizerState = offloadOptimizerState;
  const asyncCheckpoint = toBoolean(training?.async_checkpoint);
  if (asyncCheckpoint !== undefined) patch.asyncCheckpoint = asyncCheckpoint;

  // Patch only when the key exists; setSelectedModel handles model-switch reset.
  if (Object.hasOwn(training ?? {}, "vision_image_size")) {
    const raw = training?.vision_image_size;
    if (raw == null) {
      patch.visionImageSize = null;
    } else {
      // Mirrors models/training.py:_check_vision_image_size bounds.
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
  else if (lora?.use_pissa === true) patch.loraVariant = "pissa";
  else if (lora) patch.loraVariant = "lora";

  // Explicit null means LoRA+ off, unlike an absent value.
  if (Object.hasOwn(lora ?? {}, "loraplus_lr_ratio")) {
    const raw = lora?.loraplus_lr_ratio;
    if (raw === null) {
      patch.loraPlusRatio = null;
    } else {
      const loraPlusRatio = toNumber(raw);
      if (loraPlusRatio !== undefined) patch.loraPlusRatio = loraPlusRatio;
    }
  }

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

  const finetuneAudioLayers = toBoolean(lora?.finetune_audio_layers);
  if (finetuneAudioLayers !== undefined) {
    patch.finetuneAudioLayers = finetuneAudioLayers;
  } else if (finetuneLanguageLayers !== undefined) {
    // Presets and recipes from before this switch trained the audio tower.
    patch.finetuneAudioLayers = true;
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
