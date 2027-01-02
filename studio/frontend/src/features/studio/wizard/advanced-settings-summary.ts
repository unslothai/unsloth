// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CPT_LORA_HYPERPARAMS,
  DEFAULT_HYPERPARAMS,
  resolveCptTargetModules,
} from "@/config/training";
import type {
  AdvancedSettingsBaseline,
  TrainingConfigState,
} from "@/features/training";
import { trainingToggleDefaults } from "@/features/training/stores/training-config-policy";
import { isAdapterMethod } from "@/types/training";

type AdvancedSettingsState = Pick<
  TrainingConfigState,
  "trainingMethod" | keyof AdvancedSettingsBaseline
> &
  Partial<
    Pick<
      TrainingConfigState,
      | "modelType"
      | "isVisionModel"
      | "isAudioModel"
      | "isEmbeddingModel"
      | "isDatasetImage"
      | "isDatasetAudio"
      | "datasetStreaming"
      | "datasetFormat"
    >
  >;

const SCALAR_DEFAULTS = {
  optimizerType: DEFAULT_HYPERPARAMS.optimizerType,
  lrSchedulerType: DEFAULT_HYPERPARAMS.lrSchedulerType,
  weightDecay: DEFAULT_HYPERPARAMS.weightDecay,
  warmupSteps: DEFAULT_HYPERPARAMS.warmupSteps,
  saveSteps: DEFAULT_HYPERPARAMS.saveSteps,
  saveTotalLimit: DEFAULT_HYPERPARAMS.saveTotalLimit,
  evalSteps: DEFAULT_HYPERPARAMS.evalSteps,
  randomSeed: DEFAULT_HYPERPARAMS.randomSeed,
  packing: DEFAULT_HYPERPARAMS.packing,
  trainOnCompletions: DEFAULT_HYPERPARAMS.trainOnCompletions,
  gradientCheckpointing: DEFAULT_HYPERPARAMS.gradientCheckpointing,
  visionImageSize: DEFAULT_HYPERPARAMS.visionImageSize,
  finetuneVisionLayers: DEFAULT_HYPERPARAMS.finetuneVisionLayers,
  finetuneLanguageLayers: DEFAULT_HYPERPARAMS.finetuneLanguageLayers,
  finetuneAttentionModules: DEFAULT_HYPERPARAMS.finetuneAttentionModules,
  finetuneMLPModules: DEFAULT_HYPERPARAMS.finetuneMLPModules,
  finetuneAudioLayers: DEFAULT_HYPERPARAMS.finetuneAudioLayers,
} as const;

const DECISION_IGNORED_SETTINGS: ReadonlySet<string> = new Set([
  "optimizerType",
  "saveSteps",
  "saveTotalLimit",
  "packing",
  "trainOnCompletions",
  "visionImageSize",
  "finetuneVisionLayers",
  "finetuneLanguageLayers",
  "finetuneAttentionModules",
  "finetuneMLPModules",
  "finetuneAudioLayers",
  "loraVariant",
  "targetModules",
]);

function sameValues(
  left: readonly string[],
  right: readonly string[],
): boolean {
  if (left.length !== right.length) {
    return false;
  }
  const sortedLeft = [...left].sort();
  const sortedRight = [...right].sort();
  return sortedLeft.every((value, index) => value === sortedRight[index]);
}

function isIgnored(state: AdvancedSettingsState, key: string): boolean {
  return state.modelType === "decision" && DECISION_IGNORED_SETTINGS.has(key);
}

function baselineValue<K extends keyof AdvancedSettingsBaseline>(
  baseline: AdvancedSettingsBaseline | null,
  key: K,
  fallback: AdvancedSettingsState[K],
): AdvancedSettingsState[K] {
  const value = baseline?.[key];
  return value === undefined ? fallback : value;
}

function countNonDefaultScalarSettings(
  state: AdvancedSettingsState,
  baseline: AdvancedSettingsBaseline | null,
): number {
  // Objective/data restrictions turn these off automatically; that is not a user change.
  const automaticToggles = trainingToggleDefaults({
    isVisionModel: state.isVisionModel ?? false,
    isAudioModel: state.isAudioModel ?? false,
    isEmbeddingModel: state.isEmbeddingModel ?? false,
    isDatasetImage: state.isDatasetImage ?? null,
    isDatasetAudio: state.isDatasetAudio ?? false,
    modelType: state.modelType ?? null,
    datasetStreaming: state.datasetStreaming ?? false,
    datasetFormat: state.datasetFormat ?? "auto",
    trainingMethod: state.trainingMethod,
  });
  return Object.entries(SCALAR_DEFAULTS).reduce((total, [rawKey, value]) => {
    const key = rawKey as keyof typeof SCALAR_DEFAULTS;
    if (isIgnored(state, key)) {
      return total;
    }
    const expected =
      key === "packing" || key === "trainOnCompletions"
        ? baselineValue(baseline, key, value as boolean) && automaticToggles[key]
        : baselineValue(baseline, key, value);
    return state[key] === expected ? total : total + 1;
  }, 0);
}

function countNonDefaultLoraSettings(
  state: AdvancedSettingsState,
  baseline: AdvancedSettingsBaseline | null,
): number {
  const isCpt = state.trainingMethod === "cpt";
  const loraDefaults = {
    loraRank: isCpt
      ? CPT_LORA_HYPERPARAMS.loraRank
      : baselineValue(baseline, "loraRank", DEFAULT_HYPERPARAMS.loraRank),
    loraAlpha: isCpt
      ? CPT_LORA_HYPERPARAMS.loraAlpha
      : baselineValue(baseline, "loraAlpha", DEFAULT_HYPERPARAMS.loraAlpha),
    loraDropout: baselineValue(
      baseline,
      "loraDropout",
      DEFAULT_HYPERPARAMS.loraDropout,
    ),
    loraVariant: isCpt
      ? CPT_LORA_HYPERPARAMS.loraVariant
      : baselineValue(baseline, "loraVariant", DEFAULT_HYPERPARAMS.loraVariant),
  } as const;
  const count = Object.entries(loraDefaults).reduce(
    (total, [key, value]) =>
      isIgnored(state, key) || state[key as keyof typeof loraDefaults] === value
        ? total
        : total + 1,
    0,
  );
  if (isIgnored(state, "targetModules")) {
    return count;
  }
  const defaultTargetModules = isCpt
    ? resolveCptTargetModules(
        baselineValue(
          baseline,
          "targetModules",
          DEFAULT_HYPERPARAMS.targetModules,
        ),
      )
    : baselineValue(
        baseline,
        "targetModules",
        DEFAULT_HYPERPARAMS.targetModules,
      );
  return sameValues(state.targetModules, defaultTargetModules)
    ? count
    : count + 1;
}

export function countNonDefaultAdvancedSettings(
  state: AdvancedSettingsState,
  baseline: AdvancedSettingsBaseline | null = null,
): number {
  const scalarCount = countNonDefaultScalarSettings(state, baseline);
  if (!isAdapterMethod(state.trainingMethod)) {
    return scalarCount;
  }
  return scalarCount + countNonDefaultLoraSettings(state, baseline);
}
