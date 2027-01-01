// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function shouldUseVisionDatasetCheck(
  state: {
    isVisionModel: boolean;
    isDatasetImage: boolean | null;
  },
  detectedIsImage = false,
): boolean {
  return (
    state.isVisionModel && (state.isDatasetImage === true || detectedIsImage)
  );
}

/** No chat roles to ask for: these trainers find their columns themselves, embedding ones read text pairs. */
export function readsOwnColumns(state: {
  trainingMethod: string;
  modelType: string | null;
  isEmbeddingModel: boolean;
}): boolean {
  return (
    state.trainingMethod === "preference" ||
    state.trainingMethod === "grpo" ||
    state.isEmbeddingModel ||
    state.modelType === "embeddings"
  );
}

export function datasetCheckWarning(
  data: { warning?: string | null; grpo_warning?: string | null },
  state: {
    modelType: string | null;
    isEmbeddingModel: boolean;
    trainingMethod: string;
    grpoPromptColumn: string;
    grpoAnswerColumn: string;
    isRawFormat: boolean;
  },
): string | null {
  if (state.modelType === "decision") {
    return null;
  }
  if (state.trainingMethod === "grpo") {
    return state.grpoPromptColumn.trim() || state.grpoAnswerColumn.trim()
      ? null
      : (data.grpo_warning ?? null);
  }
  return state.isRawFormat || readsOwnColumns(state)
    ? null
    : (data.warning ?? null);
}
