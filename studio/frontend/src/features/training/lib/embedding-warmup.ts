// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingConfigState } from "../types/config";

export const EMBEDDING_WARMUP_RATIO = 0.03;

type WarmupState = Pick<
  TrainingConfigState,
  "isEmbeddingModel" | "modelType" | "maxSteps" | "warmupSteps" | "warmupRatio"
>;

export function embeddingWarmupRatio(state: WarmupState): number | null {
  const isEmbedding =
    state.isEmbeddingModel || state.modelType === "embeddings";
  return isEmbedding ? state.warmupRatio : null;
}

/** The warmup steps the run will use; by epochs their number is not known yet. */
export function shownWarmupSteps(state: WarmupState): number {
  const ratio = embeddingWarmupRatio(state);
  return ratio !== null && state.maxSteps > 0
    ? Math.ceil(ratio * state.maxSteps)
    : state.warmupSteps;
}

export function exportedWarmup(state: WarmupState): {
  warmup_steps?: number;
  warmup_ratio?: number;
} {
  const ratio = embeddingWarmupRatio(state);
  return ratio !== null && state.maxSteps <= 0
    ? { warmup_ratio: ratio }
    : { warmup_steps: shownWarmupSteps(state) };
}
