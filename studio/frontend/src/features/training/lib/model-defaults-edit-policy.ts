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
  "gradientCheckpointing",
  "randomSeed",
  "offloadLayers",
  "offloadVramGb",
  "offloadVramGbPerDevice",
  "prefetchDepth",
  "ggufInt8Base",
  "loraBasePrecision",
  "qatScheme",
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
