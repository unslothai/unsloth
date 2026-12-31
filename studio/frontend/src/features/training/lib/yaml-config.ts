// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import * as yaml from "js-yaml";
import type { BackendModelConfig } from "../api/models-api";
import type { TrainingConfigState } from "../types/config";
import { drafterRequestFrom } from "./drafter-config";
import { exportedWarmup } from "./embedding-warmup";
import { grpoRequestFrom } from "./grpo-config";
import { preferenceRequestFrom } from "./preference-config";
import { loraTargetModules, showsAudioLoraSwitch } from "./training-methods";

const EXPECTED_TOP_KEYS = new Set(["training", "lora", "logging", "inference"]);

export function parseYamlConfig(text: string): BackendModelConfig {
  const parsed = yaml.load(text);
  if (parsed == null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(
      "Invalid config: expected a YAML mapping with training/lora/logging sections",
    );
  }

  const raw = parsed as Record<string, unknown>;
  const unknownKeys = Object.keys(raw).filter(
    (k) => !EXPECTED_TOP_KEYS.has(k),
  );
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
  if (!isPlainTrainingObject) {
    trainingObj = { vision_image_size: null };
  } else {
    trainingObj = { ...(rawTraining as Record<string, unknown>) };
    if (!Object.hasOwn(trainingObj, "vision_image_size")) {
      trainingObj.vision_image_size = null;
    }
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
  onMac = false,
): string {
  const lora: Record<string, unknown> = {
    lora_r: state.loraRank,
    lora_alpha: state.loraAlpha,
    lora_dropout: state.loraDropout,
    // As Start sends it: an imported all-linear wins over the switches.
    target_modules: loraTargetModules(
      { ...state, isDatasetImage: includeVisionFields },
      onMac,
    ),
    use_rslora: state.loraVariant === "rslora",
    use_loftq: state.loraVariant === "loftq",
    use_dora: state.loraVariant === "dora",
    use_pissa: state.loraVariant === "pissa",
    loraplus_lr_ratio: state.loraPlusRatio,
  };

  const includeAudioField = showsAudioLoraSwitch(state, onMac);
  if (includeVisionFields || includeAudioField) {
    lora.finetune_vision_layers = state.finetuneVisionLayers;
    lora.finetune_language_layers = state.finetuneLanguageLayers;
    lora.finetune_attention_modules = state.finetuneAttentionModules;
    lora.finetune_mlp_modules = state.finetuneMLPModules;
  }
  if (includeAudioField) {
    lora.finetune_audio_layers = state.finetuneAudioLayers;
  }

  const training: Record<string, unknown> = {
    max_seq_length: state.contextLength,
    num_epochs: state.epochs,
    learning_rate: state.learningRate,
    embedding_learning_rate: state.embeddingLearningRate,
    batch_size: state.batchSize,
    gradient_accumulation_steps: state.gradientAccumulation,
    ...exportedWarmup(state),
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

  const config = {
    training,
    lora,
    logging: {
      enable_wandb: state.enableWandb,
      wandb_project: state.wandbProject,
      enable_tensorboard: state.enableTensorboard,
      tensorboard_dir: state.tensorboardDir,
      log_frequency: state.logFrequency,
    },
  };

  return yaml.dump(config, { lineWidth: -1, noRefs: true });
}
