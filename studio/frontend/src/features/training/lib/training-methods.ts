// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  DatasetFormat,
  ModelType,
  TrainingMethod,
} from "@/types/training";
import type { PreferenceMethod } from "@/config/training";
import type { DecisionLayout } from "../api/models-api";
import type { LoraVariant, TrainingConfigState } from "../types/config";

const BACKEND_TRAINING_TYPE: Record<TrainingMethod, string> = {
  qlora: "LoRA/QLoRA",
  lora: "LoRA/QLoRA",
  full: "Full Finetuning",
  cpt: "Continued Pretraining",
  grpo: "GRPO",
  // The request's rl_method names the DPO / ORPO / KTO objective.
  preference: "LoRA/QLoRA",
};

const TRAINING_METHOD_LABELS: Record<TrainingMethod, string> = {
  qlora: "QLoRA",
  lora: "LoRA",
  full: "Full",
  cpt: "CPT",
  grpo: "GRPO",
  preference: "Preference",
};

export function toBackendTrainingType(trainingMethod: TrainingMethod): string {
  return BACKEND_TRAINING_TYPE[trainingMethod];
}

export function getTrainingMethodLabel(
  trainingMethod: TrainingMethod | string,
): string {
  if (
    Object.prototype.hasOwnProperty.call(TRAINING_METHOD_LABELS, trainingMethod)
  ) {
    return TRAINING_METHOD_LABELS[trainingMethod as TrainingMethod];
  }
  return TRAINING_METHOD_LABELS.full;
}

export function isTrainingModelTypeSupportedOnDevice(
  modelType: ModelType | null,
  deviceType?: string,
): boolean {
  return (
    deviceType !== "mac" ||
    (modelType !== "audio" && modelType !== "embeddings")
  );
}

export function isTrainingLoraVariantSupportedOnDevice(
  loraVariant: LoraVariant,
  trainingMethod: TrainingMethod,
  deviceType?: string,
): boolean {
  const usesAdapter =
    trainingMethod === "qlora" ||
    trainingMethod === "lora" ||
    trainingMethod === "cpt" ||
    trainingMethod === "grpo" ||
    trainingMethod === "preference";
  return (
    deviceType !== "mac" ||
    !usesAdapter ||
    (loraVariant !== "loftq" && loraVariant !== "pissa")
  );
}

export function parseBackendTrainingMethod(
  trainingType: unknown,
  loadIn4Bit: unknown,
  rlMethod?: unknown,
): TrainingMethod {
  if (rlMethod === "grpo" || trainingType === "GRPO") {
    return "grpo";
  }
  if (
    isPreferenceMethod(rlMethod) ||
    trainingType === "DPO" ||
    trainingType === "ORPO" ||
    trainingType === "KTO"
  ) {
    return "preference";
  }
  if (trainingType === "Continued Pretraining") {
    return "cpt";
  }
  if (trainingType === "LoRA/QLoRA") {
    return loadIn4Bit ? "qlora" : "lora";
  }
  return "full";
}

export function isGrpoSupported(
  modelType: ModelType | null | undefined,
  deviceType?: string,
  flags: { isVisionModel?: boolean; isAudioModel?: boolean; isEmbeddingModel?: boolean } = {},
): boolean {
  return (
    deviceType !== "mac" &&
    (modelType === "text" || modelType === "vision" || modelType == null) &&
    // Gemma 4 E2B reads images and audio: a vision model here.
    (!flags.isAudioModel || flags.isVisionModel === true) &&
    !flags.isEmbeddingModel
  );
}

export const isPreferenceSupported = isGrpoSupported;

/** A dataset not yet checked passes. */
export function isTextDataset(config: {
  isDatasetImage: boolean | null;
  isDatasetAudio: boolean;
}): boolean {
  return config.isDatasetImage !== true && !config.isDatasetAudio;
}

type ImageLoraRun = Pick<
  TrainingConfigState,
  | "trainingMethod"
  | "modelType"
  | "isEmbeddingModel"
  | "isVisionModel"
  | "isDatasetImage"
>;

type AudioLoraRun = ImageLoraRun &
  Pick<TrainingConfigState, "isAudioInputModel" | "isDatasetAudio">;

type LoraSwitches = AudioLoraRun & Pick<
  TrainingConfigState,
  | "finetuneAudioLayers"
  | "finetuneVisionLayers"
  | "finetuneLanguageLayers"
  | "finetuneAttentionModules"
  | "finetuneMLPModules"
  | "targetModules"
  | "targetModulesTyped"
>;

function trainsLoraLayers(config: ImageLoraRun): boolean {
  return (
    (config.trainingMethod === "lora" || config.trainingMethod === "qlora") &&
    config.modelType !== "decision" &&
    config.modelType !== "embeddings" &&
    !config.isEmbeddingModel
  );
}

/** Image LoRA shows switches in place of the target module list. */
export function showsImageLoraSwitches(config: ImageLoraRun): boolean {
  return (
    trainsLoraLayers(config) &&
    config.isVisionModel &&
    config.isDatasetImage === true
  );
}

/** So does LoRA on audio data, with one more for the audio tower. MLX puts no LoRA on that tower. */
export function showsAudioLoraSwitch(
  config: AudioLoraRun,
  onMac: boolean,
): boolean {
  return (
    !onMac &&
    trainsLoraLayers(config) &&
    config.isAudioInputModel &&
    config.isDatasetAudio
  );
}

function isAllLinear(targetModules: readonly string[]): boolean {
  return targetModules.length === 1 && targetModules[0] === "all-linear";
}

export function loraSwitchesTrainNothing(config: LoraSwitches): boolean {
  const image = showsImageLoraSwitches(config);
  const audio = showsAudioLoraSwitch(config, false);
  return (
    (image || audio) &&
    !(config.targetModulesTyped && isAllLinear(config.targetModules)) &&
    ((!(image && config.finetuneVisionLayers) &&
      !(audio && config.finetuneAudioLayers) &&
      !config.finetuneLanguageLayers) ||
      (!config.finetuneAttentionModules && !config.finetuneMLPModules))
  );
}

/** "all-linear" trains every layer whatever the switches say, and many vision presets set it. With a switch off no
 * list is sent, so the trainer picks the layers by the switches. MLX applies them to "all-linear" itself. */
export function loraTargetModules(
  config: LoraSwitches & Pick<TrainingConfigState, "modelFormat">,
  onMac: boolean,
): string[] {
  const image = showsImageLoraSwitches(config);
  const audio = showsAudioLoraSwitch(config, onMac);
  const allOn =
    (!image || config.finetuneVisionLayers) &&
    (!audio || config.finetuneAudioLayers) &&
    config.finetuneLanguageLayers &&
    config.finetuneAttentionModules &&
    config.finetuneMLPModules;
  return (audio || (image && !config.isDatasetAudio)) &&
    !allOn &&
    isAllLinear(config.targetModules) &&
    !config.targetModulesTyped &&
    config.modelFormat !== "adapter" &&
    !onMac
    ? []
    : config.targetModules;
}

export function isPreferenceMethod(value: unknown): value is PreferenceMethod {
  return value === "dpo" || value === "orpo" || value === "kto";
}

export function isRawTextDatasetFormat(datasetFormat: DatasetFormat): boolean {
  return datasetFormat === "raw";
}

export function trainingTakesContextLength(
  modelType: ModelType | null | undefined,
  layout: DecisionLayout | null | undefined,
): boolean {
  return modelType !== "decision" || layout === "clef" || layout === "llm";
}
