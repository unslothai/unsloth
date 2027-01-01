// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CPT_LORA_HYPERPARAMS,
  DEFAULT_HYPERPARAMS,
  LR_DEFAULT_CPT,
  LR_DEFAULT_DECISION_FULL,
  LR_DEFAULT_FULL,
  LR_DEFAULT_GRPO,
  LR_DEFAULT_PREFERENCE,
  LR_DEFAULT_LORA,
  TARGET_MODULES,
  resolveCptTargetModules,
} from "@/config/training";
import { isAdapterMethod } from "@/types/training";
import type { TrainingMethod } from "@/types/training";
import { isRawTextDatasetFormat } from "../lib/training-methods";
import type {
  TrainingConfigState,
  TrainingMethodProvenance,
} from "../types/config";

type TrainingMethodStatePatch = Partial<
  Pick<
    TrainingConfigState,
    | "trainingMethod"
    | "learningRate"
    | "loraRank"
    | "loraAlpha"
    | "loraVariant"
    | "targetModules"
    | "datasetFormat"
    | "trainOnCompletions"
    | "trainingMethodProvenance"
  >
>;

function getCptTrainingPatch(
  currentTargetModules: readonly string[],
): TrainingMethodStatePatch {
  return {
    ...CPT_LORA_HYPERPARAMS,
    targetModules: resolveCptTargetModules(currentTargetModules),
    datasetFormat: "raw",
    trainOnCompletions: false,
  };
}

export function getCptModelDefaultsPatch(
  currentTargetModules: readonly string[] = DEFAULT_HYPERPARAMS.targetModules,
): TrainingMethodStatePatch {
  return {
    ...getCptTrainingPatch(currentTargetModules),
    learningRate: LR_DEFAULT_CPT,
  };
}

function getRestoreFromCptPatch(
  provenance: TrainingMethodProvenance,
): TrainingMethodStatePatch {
  return {
    loraRank: provenance.loraRankBeforeCpt ?? DEFAULT_HYPERPARAMS.loraRank,
    loraAlpha: provenance.loraAlphaBeforeCpt ?? DEFAULT_HYPERPARAMS.loraAlpha,
    loraVariant:
      provenance.loraVariantBeforeCpt ?? DEFAULT_HYPERPARAMS.loraVariant,
    targetModules: provenance.targetModulesBeforeCpt ?? TARGET_MODULES,
  };
}

/** The rate a GRPO or Preference run starts from: model recipes only carry one for LoRA. */
export function objectiveLearningRate(
  method: TrainingMethod,
): number | undefined {
  if (method === "grpo") {
    return LR_DEFAULT_GRPO;
  }
  return method === "preference" ? LR_DEFAULT_PREFERENCE : undefined;
}

function resolveTrainingMethodLearningRate(
  prevMethod: TrainingMethod,
  nextMethod: TrainingMethod,
  learningRateManuallySet: boolean,
  modelAdapterLearningRate: number | null,
  isDecision: boolean,
): number | undefined {
  if (learningRateManuallySet) {
    return undefined;
  }

  const wasCpt = prevMethod === "cpt";
  const wasAdapter = isAdapterMethod(prevMethod);
  const nowAdapter = isAdapterMethod(nextMethod);

  if (nextMethod === "cpt") {
    return LR_DEFAULT_CPT;
  }
  const objectiveRate = objectiveLearningRate(nextMethod);
  if (objectiveRate !== undefined) {
    return objectiveRate;
  }
  if (
    (wasCpt || prevMethod === "grpo" || prevMethod === "preference") &&
    nowAdapter
  ) {
    return modelAdapterLearningRate ?? LR_DEFAULT_LORA;
  }
  if (wasAdapter && nowAdapter) {
    return undefined;
  }
  if (nowAdapter) {
    return modelAdapterLearningRate ?? LR_DEFAULT_LORA;
  }
  return isDecision ? LR_DEFAULT_DECISION_FULL : LR_DEFAULT_FULL;
}

// Re-checked at exit: modality or streaming learned inside CPT still vetoes a saved true.
function completionsAllowedOnExit(
  state: Pick<
    TrainingConfigState,
    | "datasetStreaming"
    | "isEmbeddingModel"
    | "isVisionModel"
    | "isAudioModel"
    | "isDatasetImage"
    | "isDatasetAudio"
  >,
): boolean {
  if (state.datasetStreaming || state.isEmbeddingModel) return false;
  if (state.isAudioModel && !state.isVisionModel) {
    return false;
  }
  return true;
}

export function buildTrainingMethodPatch(
  state: Pick<
    TrainingConfigState,
    | "trainingMethod"
    | "trainingMethodProvenance"
    | "datasetFormat"
    | "targetModules"
    | "loraRank"
    | "loraAlpha"
    | "loraVariant"
    | "trainOnCompletions"
    | "datasetStreaming"
    | "selectedModel"
    | "modelDefaultsAppliedFor"
    | "modelType"
    | "isEmbeddingModel"
    | "isVisionModel"
    | "isAudioModel"
    | "isDatasetImage"
    | "isDatasetAudio"
  >,
  nextMethod: TrainingMethod,
): TrainingMethodStatePatch {
  const prevMethod = state.trainingMethod;
  const patch: TrainingMethodStatePatch = { trainingMethod: nextMethod };
  const provenance = { ...state.trainingMethodProvenance };

  if (prevMethod !== "cpt" && nextMethod === "cpt") {
    provenance.datasetFormatBeforeCpt = isRawTextDatasetFormat(
      state.datasetFormat,
    )
      ? null
      : state.datasetFormat;
    provenance.targetModulesBeforeCpt = [...state.targetModules];
    provenance.loraRankBeforeCpt = state.loraRank;
    provenance.loraAlphaBeforeCpt = state.loraAlpha;
    provenance.loraVariantBeforeCpt = state.loraVariant;
    provenance.trainOnCompletionsBeforeCpt =
      state.modelDefaultsAppliedFor === state.selectedModel
        ? state.trainOnCompletions
        : null;
    Object.assign(patch, getCptTrainingPatch(state.targetModules));
  }
  if (prevMethod === "cpt" && nextMethod !== "cpt") {
    Object.assign(patch, getRestoreFromCptPatch(provenance));
    if (provenance.datasetFormatBeforeCpt !== null) {
      patch.datasetFormat = provenance.datasetFormatBeforeCpt;
      if (
        provenance.trainOnCompletionsBeforeCpt &&
        completionsAllowedOnExit(state)
      ) {
        patch.trainOnCompletions = true;
      }
    }
    provenance.datasetFormatBeforeCpt = null;
    provenance.targetModulesBeforeCpt = null;
    provenance.loraRankBeforeCpt = null;
    provenance.loraAlphaBeforeCpt = null;
    provenance.loraVariantBeforeCpt = null;
    provenance.trainOnCompletionsBeforeCpt = null;
  }

  const learningRate = resolveTrainingMethodLearningRate(
    prevMethod,
    nextMethod,
    provenance.learningRateManuallySet,
    provenance.modelAdapterLearningRate,
    state.modelType === "decision",
  );
  if (learningRate !== undefined) {
    patch.learningRate = learningRate;
  }
  patch.trainingMethodProvenance = provenance;
  return patch;
}
