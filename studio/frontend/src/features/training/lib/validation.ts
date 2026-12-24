// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { validateHubResourceId } from "@/components/resource-picker/hub-resource-id";
import {
  CPT_EMBEDDING_MODULES,
  GRPO_FORMAT_WARMUP_MIN_CONTEXT,
} from "@/config/training";
import type { TranslationKey } from "@/i18n";
import { isAdapterMethod } from "@/types/training";
import type { TrainingConfigState } from "../types/config";
import { requiresExplicitCachedDatasetSplit } from "./dataset-split-policy";
import {
  validateManualDatasetSplit,
  validateManualDatasetSubset,
} from "./manual-dataset-options";
import { isLocalTrainingModelSelection } from "./model-selection";
import { isUntrainableModelFormat } from "./model-support";
import { grpoValidationError } from "./grpo-config";
import { preferenceValidationError } from "./preference-config";
import {
  isGrpoSupported,
  isTrainingLoraVariantSupportedOnDevice,
  isTrainingModelTypeSupportedOnDevice,
} from "./training-methods";
import {
  effectiveTrainingObjective,
  isPreferenceObjective,
} from "./rl-roles";

function trainsRl(config: TrainingConfigState): boolean {
  const objective = effectiveTrainingObjective(config);
  return (
    config.trainingMethod !== "cpt" &&
    (objective === "grpo" || isPreferenceObjective(objective))
  );
}

export type StartValidationResult =
  | { ok: true; errorKey: null }
  | { ok: false; errorKey: TranslationKey };

export const RL_SYSTEM_PROMPT_MAX_CHARS = 8000;
/** The backend's `grpo_rewards` max_length. */
export const MAX_GRPO_REWARDS = 16;

function isTrainingConfigSupportedOnDevice(
  config: TrainingConfigState,
  deviceType?: string,
): boolean {
  if (!isTrainingModelTypeSupportedOnDevice(config.modelType, deviceType)) {
    return false;
  }
  if (
    !isTrainingLoraVariantSupportedOnDevice(
      config.loraVariant,
      config.trainingMethod,
      deviceType,
    )
  ) {
    return false;
  }
  if (deviceType !== "mac") {
    return true;
  }
  // MLX trains audio only as input to an audio-capable vision-language model (Gemma 3n/4).
  const audioVlm = config.isVisionModel && config.isAudioModel;
  return !(
    config.isEmbeddingModel ||
    (hasChatAudioRows(config, deviceType) && !audioVlm)
  );
}

/** A Mac Clef (or Clef-head LLM) trainer reads its own audio rows; elsewhere, and for Laya, they train as text. */
function hasChatAudioRows(
  config: TrainingConfigState,
  deviceType?: string,
): boolean {
  const trainerReadsRows =
    deviceType === "mac" &&
    config.modelType === "decision" &&
    (config.decisionLayout === "clef" || config.decisionLayout === "llm");
  return config.isDatasetAudio === true && !trainerReadsRows;
}

export function hasIncompatibleTrainingModalities(
  config: TrainingConfigState,
  deviceType?: string,
): boolean {
  return (
    (!config.isVisionModel && config.isDatasetImage === true) ||
    // Unknown means tokenizer_config.json was unreadable (gated, offline), not that audio is
    // missing; let the run fail on the real download error.
    (!config.audioCapabilityUnknown &&
      !config.isAudioModel &&
      hasChatAudioRows(config, deviceType))
  );
}

export function validateS3Source(
  config: TrainingConfigState,
): StartValidationResult {
  // Audio manifests are rewritten to downloaded paths (#4539); image references are not.
  if (config.modelType === "vision" || config.isVisionModel) {
    return {
      ok: false,
      errorKey: "studio.training.validation.s3MultimodalUnsupported",
    };
  }
  const s3 = config.s3Config;
  if (!s3 || !s3.bucket.trim()) {
    return {
      ok: false,
      errorKey: "studio.training.validation.s3BucketRequired",
    };
  }
  const hasKeys = Boolean(s3.accessKeyId && s3.secretAccessKey);
  if (!s3.useIamRole && !hasKeys) {
    return {
      ok: false,
      errorKey: "studio.training.validation.s3CredentialsRequired",
    };
  }
  return { ok: true, errorKey: null };
}

function validateDatasetSelection(
  config: TrainingConfigState,
): StartValidationResult {
  if (config.datasetSource === "huggingface") {
    if (!config.dataset) {
      return {
        ok: false,
        errorKey: "studio.training.validation.hfDatasetRequired",
      };
    }
    if (!validateHubResourceId(config.dataset).ok) {
      return {
        ok: false,
        errorKey: "studio.datasetPicker.reasonInvalidHubId",
      };
    }
    if (config.manualDatasetOptionsValid === false) {
      return {
        ok: false,
        errorKey: "studio.dataset.selectors.manualInvalid",
      };
    }
    const requiresSplit = requiresExplicitCachedDatasetSplit(config);
    if (requiresSplit) {
      return {
        ok: false,
        errorKey: "studio.training.validation.hfDatasetSplitRequired",
      };
    }
    if (
      validateManualDatasetSubset(config.datasetSubset ?? "") !== null ||
      validateManualDatasetSplit(
        config.datasetSplit ?? "",
        false,
        !config.datasetStreaming,
      ) !== null ||
      validateManualDatasetSplit(
        config.datasetEvalSplit ?? "",
        false,
        !config.datasetStreaming,
      ) !== null
    ) {
      return {
        ok: false,
        errorKey: "studio.dataset.selectors.manualInvalid",
      };
    }
  } else if (config.datasetSource === "upload") {
    if (!config.uploadedFile) {
      return {
        ok: false,
        errorKey: "studio.training.validation.localDatasetRequired",
      };
    }
  } else if (config.datasetSource === "s3") {
    // The backend can't read RL column roles from S3 data yet.
    if (trainsRl(config)) {
      return { ok: false, errorKey: "rl.dataset.s3Unsupported" };
    }
    return validateS3Source(config);
  } else {
    return {
      ok: false,
      errorKey: "studio.training.validation.unsupportedDatasetSource",
    };
  }

  return { ok: true, errorKey: null };
}

export function validateTrainingConfig(
  config: TrainingConfigState,
  deviceType?: string,
  isOwner = true,
): StartValidationResult {
  if (!config.selectedModel) {
    return {
      ok: false,
      errorKey: "studio.training.validation.modelRequired",
    };
  }
  if (
    !isLocalTrainingModelSelection({
      model: config.selectedModel,
      knownCached: config.modelKnownCached,
      localPath: config.modelLocalPath,
    }) &&
    !validateHubResourceId(config.selectedModel).ok
  ) {
    return {
      ok: false,
      errorKey: "studio.modelPicker.reasonInvalidHubId",
    };
  }
  if (config.modelFormat === "gguf") {
    // A GGUF trains a LoRA on its frozen packed weights; full finetuning and CPT have no packed path.
    if (config.trainingMethod !== "lora" && config.trainingMethod !== "qlora") {
      return { ok: false, errorKey: "studio.modelPicker.reasonGgufNeedsLora" };
    }
  } else if (isUntrainableModelFormat(config.modelFormat)) {
    // Adapter format is valid when continuing LoRA / CPT from a saved adapter (#13140).
    // Decision and embedding runs build a fresh adapter, so they need a base.
    // Only a saved local adapter folder is continued; a Hub adapter repo is not yet.
    if (
      !isAdapterMethod(config.trainingMethod) ||
      !isLocalTrainingModelSelection({
        model: config.selectedModel,
        knownCached: config.modelKnownCached,
        localPath: config.modelLocalPath,
      }) ||
      config.modelType === "decision" ||
      config.isEmbeddingModel
    ) {
      return { ok: false, errorKey: "studio.modelPicker.reasonAdapter" };
    }
  }

  if (!isTrainingConfigSupportedOnDevice(config, deviceType)) {
    return {
      ok: false,
      errorKey: "studio.params.notSupportedAppleSilicon",
    };
  }
  if (config.modelType === "decision" && !isOwner) {
    return {
      ok: false,
      errorKey: "studio.training.validation.decisionOwnerOnly",
    };
  }

  if (!Number.isFinite(config.learningRate) || config.learningRate <= 0) {
    return {
      ok: false,
      errorKey: "studio.training.validation.learningRatePositive",
    };
  }
  if (config.loraVariant === "pissa" && config.trainingMethod === "qlora") {
    return { ok: false, errorKey: "studio.params.pissaNeeds16bit" };
  }
  if (
    config.trainingMethod !== "full" &&
    config.loraPlusRatio != null &&
    (!Number.isFinite(config.loraPlusRatio) ||
      config.loraPlusRatio <= 0 ||
      config.loraPlusRatio > 1024)
  ) {
    return {
      ok: false,
      errorKey: "studio.training.validation.loraPlusRatioRange",
    };
  }
  if (config.trainingMethod === "grpo") {
    if (
      !isGrpoSupported(config.modelType, deviceType, config) ||
      config.isDatasetImage === true ||
      config.isDatasetAudio ||
      config.datasetStreaming
    ) {
      return { ok: false, errorKey: "studio.training.validation.grpoTextOnly" };
    }
    const grpoError = grpoValidationError(
      config.grpo,
      config.batchSize,
      config.gradientAccumulation,
      config.contextLength,
    );
    if (grpoError) {
      return { ok: false, errorKey: grpoError };
    }
  }
  if (config.trainingMethod === "preference") {
    if (
      !isGrpoSupported(config.modelType, deviceType, config) ||
      config.isDatasetImage === true ||
      config.isDatasetAudio ||
      config.datasetStreaming
    ) {
      return { ok: false, errorKey: "studio.training.validation.preferenceTextOnly" };
    }
    const preferenceError = preferenceValidationError(
      config.preference,
      config.batchSize,
      config.contextLength,
    );
    if (preferenceError) {
      return { ok: false, errorKey: preferenceError };
    }
  }
  if (deviceType === "mac" && trainsRl(config)) {
    return { ok: false, errorKey: "rl.objective.macLocked" };
  }
  if (
    effectiveTrainingObjective(config) === "grpo" &&
    config.trainingMethod !== "cpt"
  ) {
    // The backend refuses both: GRPO needs a reward with a learning signal.
    if (config.grpoRewards.length === 0) {
      return { ok: false, errorKey: "rl.rewards.empty" };
    }
    if (config.grpoRewards.every((r) => !r.weight)) {
      return { ok: false, errorKey: "rl.rewards.allZeroWeights" };
    }
    // An imported YAML can list more than the picker allows.
    if (config.grpoRewards.length > MAX_GRPO_REWARDS) {
      return { ok: false, errorKey: "rl.rewards.tooMany" };
    }
    // Matches the backend's max_length on rl_system_prompt.
    if (config.grpoSystemPrompt.length > RL_SYSTEM_PROMPT_MAX_CHARS) {
      return { ok: false, errorKey: "rl.prompt.systemPromptTooLong" };
    }
    // The backend refuses a warm-up whose long examples don't fit the context.
    if (
      config.grpoReasoningFormat &&
      config.grpoFormatWarmupSteps > 0 &&
      config.contextLength < GRPO_FORMAT_WARMUP_MIN_CONTEXT
    ) {
      return { ok: false, errorKey: "rl.prompt.warmupContextStart" };
    }
    // The backend keeps half the context for the warm-up's answers, so the prompt gets the rest.
    if (config.grpoReasoningFormat && config.grpoFormatWarmupSteps > 0) {
      const answers = Math.floor(Math.max(config.contextLength || 2048, 64) / 2);
      const prompt = config.rlMaxPromptLength || Math.floor(config.contextLength / 4);
      if (prompt + answers > config.contextLength) {
        return { ok: false, errorKey: "rl.prompt.warmupPromptStart" };
      }
    }
  }
  if (
    config.trainingMethod === "cpt" &&
    config.embeddingLearningRate != null &&
    (!Number.isFinite(config.embeddingLearningRate) ||
      config.embeddingLearningRate <= 0 ||
      config.embeddingLearningRate >= 1)
  ) {
    return {
      ok: false,
      errorKey: "studio.training.validation.embeddingLearningRateRange",
    };
  }
  if (
    config.trainingMethod === "cpt" &&
    config.modelFormat !== "adapter" &&
    !config.isEmbeddingModel &&
    config.modelType !== "embeddings" &&
    config.targetModules.every((module) =>
      CPT_EMBEDDING_MODULES.some(
        (embeddingModule) => embeddingModule === module.split(".").pop(),
      ),
    )
  ) {
    return {
      ok: false,
      errorKey: "studio.training.validation.cptLoraTargetRequired",
    };
  }

  return validateDatasetSelection(config);
}
