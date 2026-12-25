// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  DatasetFormat,
  ModelType,
  TrainingMethod,
} from "@/types/training";
import type { PreferenceMethod } from "@/config/training";
import type { DecisionLayout } from "../api/models-api";
import type { LoraVariant } from "../types/config";

const BACKEND_TRAINING_TYPE: Record<TrainingMethod, string> = {
  qlora: "LoRA/QLoRA",
  lora: "LoRA/QLoRA",
  full: "Full Finetuning",
  cpt: "Continued Pretraining",
  // The API takes "GRPO" and stores it as a LoRA/QLoRA run with rl_method "grpo".
  grpo: "GRPO",
  // DPO / ORPO / KTO: a LoRA/QLoRA run; the request's rl_method names the objective.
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

/** GRPO trains text and vision models, from text rows, on a CUDA / ROCm GPU (no MLX, embedding, decision or audio-only models). */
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

/** DPO / ORPO / KTO in Studio: the same scope as GRPO. */
export const isPreferenceSupported = isGrpoSupported;

/** GRPO and DPO / ORPO / KTO read text rows only; a dataset that is not checked yet passes. */
export function isTextDataset(config: {
  isDatasetImage: boolean | null;
  isDatasetAudio: boolean;
}): boolean {
  return config.isDatasetImage !== true && !config.isDatasetAudio;
}

export function isPreferenceMethod(value: unknown): value is PreferenceMethod {
  return value === "dpo" || value === "orpo" || value === "kto";
}

/** Methods that are a training objective of their own, so the Objective selector does not apply. */
export function methodSetsObjective(
  method: TrainingMethod | undefined,
): boolean {
  return method === "cpt" || method === "grpo" || method === "preference";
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
