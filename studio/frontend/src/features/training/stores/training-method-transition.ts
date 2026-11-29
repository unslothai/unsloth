// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CPT_LORA_HYPERPARAMS,
  DEFAULT_HYPERPARAMS,
  LR_DEFAULT_CPT,
  LR_DEFAULT_DECISION_FULL,
  LR_DEFAULT_DPO,
  LR_DEFAULT_FULL,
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
    | "datasetManualMapping"
    | "packing"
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
  const wasDpo = prevMethod === "dpo";
  const wasAdapter = isAdapterMethod(prevMethod);
  const nowAdapter = isAdapterMethod(nextMethod);

  if (nextMethod === "dpo") {
    return LR_DEFAULT_DPO;
  }
  if (nextMethod === "cpt") {
    return LR_DEFAULT_CPT;
  }
  if (wasCpt && nowAdapter) {
    return modelAdapterLearningRate ?? LR_DEFAULT_LORA;
  }
  if (wasDpo && nowAdapter) {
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
    | "datasetManualMapping"
    | "packing"
    | "trainOnCompletions"
    | "targetModules"
    | "loraRank"
    | "loraAlpha"
    | "loraVariant"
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

  if (prevMethod === "dpo" && nextMethod === "dpo") {
    patch.trainingMethodProvenance = provenance;
    return patch;
  }

  // CPT -> DPO must restore the pre-CPT format rather than raw.
  let datasetFormat = state.datasetFormat;
  let datasetManualMapping = state.datasetManualMapping;
  let packing = state.packing;
  let trainOnCompletions = state.trainOnCompletions;
  let targetModules = state.targetModules;
  let loraRank = state.loraRank;
  let loraAlpha = state.loraAlpha;
  let loraVariant = state.loraVariant;
  if (prevMethod === "cpt" && nextMethod !== "cpt") {
    const restored = getRestoreFromCptPatch(provenance);
    Object.assign(patch, restored);
    targetModules = restored.targetModules ?? targetModules;
    loraRank = restored.loraRank ?? loraRank;
    loraAlpha = restored.loraAlpha ?? loraAlpha;
    loraVariant = restored.loraVariant ?? loraVariant;
    if (provenance.datasetFormatBeforeCpt != null) {
      datasetFormat = provenance.datasetFormatBeforeCpt;
      patch.datasetFormat = datasetFormat;
      if (
        provenance.trainOnCompletionsBeforeCpt &&
        completionsAllowedOnExit(state)
      ) {
        trainOnCompletions = true;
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
  if (prevMethod === "dpo") {
    datasetFormat = provenance.datasetFormatBeforeDpo ?? datasetFormat;
    datasetManualMapping =
      provenance.datasetManualMappingBeforeDpo ?? datasetManualMapping;
    packing = provenance.packingBeforeDpo ?? packing;
    trainOnCompletions =
      provenance.trainOnCompletionsBeforeDpo ?? trainOnCompletions;
    patch.datasetFormat = datasetFormat;
    patch.datasetManualMapping = datasetManualMapping;
    patch.packing = packing;
    patch.trainOnCompletions = trainOnCompletions;
    provenance.datasetFormatBeforeDpo = null;
    provenance.datasetManualMappingBeforeDpo = null;
    provenance.packingBeforeDpo = null;
    provenance.trainOnCompletionsBeforeDpo = null;
  }

  if (prevMethod !== "cpt" && nextMethod === "cpt") {
    provenance.datasetFormatBeforeCpt = isRawTextDatasetFormat(datasetFormat)
      ? null
      : datasetFormat;
    provenance.targetModulesBeforeCpt = [...targetModules];
    provenance.loraRankBeforeCpt = loraRank;
    provenance.loraAlphaBeforeCpt = loraAlpha;
    provenance.loraVariantBeforeCpt = loraVariant;
    provenance.trainOnCompletionsBeforeCpt =
      state.modelDefaultsAppliedFor === state.selectedModel
        ? trainOnCompletions
        : null;
    Object.assign(patch, getCptTrainingPatch(targetModules));
  }
  if (prevMethod !== "dpo" && nextMethod === "dpo") {
    provenance.datasetFormatBeforeDpo = datasetFormat;
    provenance.datasetManualMappingBeforeDpo = { ...datasetManualMapping };
    provenance.packingBeforeDpo = packing;
    provenance.trainOnCompletionsBeforeDpo = trainOnCompletions;
    patch.datasetFormat = "preference";
    patch.datasetManualMapping = {};
    patch.packing = false;
    patch.trainOnCompletions = false;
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
