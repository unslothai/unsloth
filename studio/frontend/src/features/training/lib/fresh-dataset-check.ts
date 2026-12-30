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

export function readsOwnColumns(trainingMethod: string): boolean {
  return trainingMethod === "preference" || trainingMethod === "grpo";
}

/** `grpo_warning` is about the columns that GRPO picks on Auto. */
export function datasetCheckWarning(
  data: { warning?: string | null; grpo_warning?: string | null },
  state: {
    modelType: string | null;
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
  return state.isRawFormat || readsOwnColumns(state.trainingMethod)
    ? null
    : (data.warning ?? null);
}
