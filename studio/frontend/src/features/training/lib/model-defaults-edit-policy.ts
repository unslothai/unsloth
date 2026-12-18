// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingConfigState } from "../types/config";

export const MODEL_DEFAULT_STATE_KEYS = [
  "epochs",
  "contextLength",
  "learningRate",
  "embeddingLearningRate",
  "optimizerType",
  "lrSchedulerType",
  "loraRank",
  "loraAlpha",
  "loraDropout",
  "loraVariant",
  "loraPlusRatio",
  "batchSize",
  "gradientAccumulation",
  "weightDecay",
  "warmupSteps",
  "maxSteps",
  "saveSteps",
  "saveTotalLimit",
  "evalSteps",
  "packing",
  "trainOnCompletions",
  "chatTemplate",
  "gradientCheckpointing",
  "randomSeed",
  "offloadLayers",
  "offloadVramGb",
  "offloadVramGbPerDevice",
  "offloadExpertLoraLowerRank",
  "prefetchDepth",
  "ggufInt8Base",
  "loraBasePrecision",
  "qatScheme",
  "qatDistill",
  "fullFinetuningPrecision",
  "offloadOptimizerState",
  "asyncCheckpoint",
  "visionImageSize",
  "enableWandb",
  "wandbProject",
  "enableTensorboard",
  "tensorboardDir",
  "logFrequency",
  "finetuneVisionLayers",
  "trustRemoteCode",
  "finetuneLanguageLayers",
  "finetuneAttentionModules",
  "finetuneMLPModules",
  "targetModules",
] as const satisfies readonly (keyof TrainingConfigState)[];

export type ModelDefaultsPatch = Partial<
  Pick<TrainingConfigState, (typeof MODEL_DEFAULT_STATE_KEYS)[number]>
>;

export function trainingConfigPatchTouchesModelDefaults(
  patch: Partial<TrainingConfigState>,
): boolean {
  return MODEL_DEFAULT_STATE_KEYS.some((key) => Object.hasOwn(patch, key));
}

// The headline fields a model pick can replace; named in the notice so a reset is never silent.
export const MODEL_DEFAULT_NOTICE_KEYS = [
  "maxSteps",
  "epochs",
  "batchSize",
  "gradientAccumulation",
  "contextLength",
  "learningRate",
] as const satisfies readonly (keyof TrainingConfigState)[];

/** Fields the user moved off the previous model's defaults that the new model's defaults overwrite. */
export function replacedModelDefaultEdits(
  previousDefaults: Partial<TrainingConfigState> | null,
  current: Partial<TrainingConfigState>,
  next: Partial<TrainingConfigState>,
): (typeof MODEL_DEFAULT_NOTICE_KEYS)[number][] {
  if (!previousDefaults) {
    return [];
  }
  return MODEL_DEFAULT_NOTICE_KEYS.filter(
    (key) =>
      previousDefaults[key] !== undefined &&
      next[key] !== undefined &&
      current[key] !== previousDefaults[key] &&
      next[key] !== current[key],
  );
}
