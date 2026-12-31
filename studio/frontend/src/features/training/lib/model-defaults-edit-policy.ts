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
  "finetuneAudioLayers",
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

type ModelDefaultKey = (typeof MODEL_DEFAULT_STATE_KEYS)[number];
export type ModelDefaultFieldEdits = Partial<Record<ModelDefaultKey, number>>;

export function countModelDefaultFieldEdits(
  edits: ModelDefaultFieldEdits,
  patch: Partial<TrainingConfigState>,
): ModelDefaultFieldEdits {
  const next = { ...edits };
  for (const key of MODEL_DEFAULT_STATE_KEYS) {
    if (Object.hasOwn(patch, key)) next[key] = (next[key] ?? 0) + 1;
  }
  return next;
}

export function modelDefaultsEditedSince(
  baseline: ModelDefaultFieldEdits,
  edits: ModelDefaultFieldEdits,
): ModelDefaultKey[] {
  return MODEL_DEFAULT_STATE_KEYS.filter((key) => edits[key] !== baseline[key]);
}

export function withoutEditedModelDefaults(
  defaults: ModelDefaultsPatch,
  edited: ReadonlySet<ModelDefaultKey>,
): ModelDefaultsPatch {
  const kept = { ...defaults };
  for (const key of edited) {
    // Both follow from the choices the user made and the model, so the new model still counts.
    if (key !== "packing" && key !== "trainOnCompletions") delete kept[key];
  }
  // Max Steps above 0 switches Epochs off, so the two only make sense together.
  if (edited.has("epochs") || edited.has("maxSteps")) {
    delete kept.epochs;
    delete kept.maxSteps;
  }
  return kept;
}

// Named in the notice so a reset is never silent.
export const MODEL_DEFAULT_NOTICE_KEYS = [
  "maxSteps",
  "epochs",
  "batchSize",
  "gradientAccumulation",
  "contextLength",
  "learningRate",
] as const satisfies readonly (keyof TrainingConfigState)[];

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
