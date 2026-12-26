// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingConfigState } from "../types/config.ts";
import type { ParallelMode } from "../types/parallel.ts";
import { showsGpuSection } from "./parallel-plan.ts";
import { isRawTextDatasetFormat } from "./training-methods.ts";

export const MIN_SUGGESTED_STEPS = 30;
export const MAX_SUGGESTED_STEPS = 3000;

export type LlmStepGuidance = {
  rows: number;
  /** Batch size x grad accumulation x data-parallel replicas. */
  effectiveBatch: number;
  passSteps: number;
  suggestedSteps: number;
  kind: "pass" | "floor" | "cap";
};

function sliceBound(value: string | null | undefined): number | null {
  if (value == null || value.trim() === "") return null;
  const num = Number(value.trim());
  return Number.isInteger(num) && num >= 0 ? num : null;
}

/** sliceEnd is inclusive. */
export function trainedRowCount(
  totalRows: number | null | undefined,
  sliceStart?: string | null,
  sliceEnd?: string | null,
): number | null {
  if (totalRows == null || !(totalRows > 0)) return null;
  const start = sliceBound(sliceStart) ?? 0;
  const endExclusive = Math.min(
    totalRows,
    (sliceBound(sliceEnd) ?? totalRows - 1) + 1,
  );
  const rows = endExclusive - start;
  return rows > 0 ? rows : null;
}

/** Mirrors split_dataset_for_evaluation in core/training/eval_dataset.py. */
export function rowsAfterAutomaticEvalHoldout(
  rows: number,
  config: Pick<
    TrainingConfigState,
    "isAudioModel" | "isVisionModel" | "isDatasetAudio" | "trainingMethod" | "datasetFormat"
  >,
  isMlx: boolean,
): number {
  if (config.trainingMethod === "cpt" || isRawTextDatasetFormat(config.datasetFormat)) return rows;
  const standaloneAudio = config.isAudioModel && !config.isVisionModel;
  const torchAudioVlm = !isMlx && config.isAudioModel && config.isDatasetAudio;
  if (rows < 32 || standaloneAudio || torchAudioVlm) return rows;
  return rows - Math.min(
    Math.floor(rows / 2),
    Math.max(16, Math.min(128, Math.floor(0.05 * rows))),
  );
}

type PlanLayout = {
  mode: ParallelMode;
  worldSize: number;
  spec: string | null;
};

const MODEL_PARALLEL_AXES = new Set([
  "tp",
  "pp",
  "cp",
  "tp_size",
  "pp_size",
  "cp_size",
]);

/** Mirrors parallel_launch.data_parallel_size. */
export function planDataParallelSize(plan: PlanLayout): number | null {
  if (plan.mode === "single" || plan.mode === "layer_split") return 1;
  const world = Math.floor(plan.worldSize);
  if (!(world >= 1)) return null;
  if (world === 1) return 1;
  if (plan.spec == null || plan.spec.trim() === "") return null;
  let modelRanks = 1;
  for (const part of plan.spec.replaceAll(";", ",").split(",")) {
    const [rawKey, ...rest] = part.split("=");
    const key = rawKey.trim().toLowerCase();
    if (!MODEL_PARALLEL_AXES.has(key)) continue;
    const value = Number(rest.join("=").trim());
    if (!Number.isInteger(value)) return null;
    modelRanks *= Math.max(1, value);
  }
  return Math.max(1, Math.floor(world / modelRanks));
}

export function runDataParallelSize(state: {
  capabilitiesStatus: string;
  gpuCount: number | null;
  plan: (PlanLayout & { error?: unknown }) | null;
  planFresh?: boolean;
}): number | null {
  if (state.gpuCount == null) {
    return state.capabilitiesStatus === "loading" ? null : 1;
  }
  if (!showsGpuSection(state.gpuCount)) return 1;
  if (!state.plan || state.plan.error || state.planFresh === false) return null;
  return planDataParallelSize(state.plan);
}

export function llmStepGuidance(
  rows: number | null | undefined,
  batchSize: number,
  gradientAccumulation: number,
  dataParallelSize: number | null = 1,
): LlmStepGuidance | null {
  if (rows == null || !(rows > 0)) return null;
  if (dataParallelSize == null || !(dataParallelSize >= 1)) return null;
  const effectiveBatch =
    Math.max(1, Math.floor(batchSize) || 1) *
    Math.max(1, Math.floor(gradientAccumulation) || 1) *
    Math.floor(dataParallelSize);
  const passSteps = Math.ceil(rows / effectiveBatch);
  if (passSteps < MIN_SUGGESTED_STEPS) {
    return {
      rows,
      effectiveBatch,
      passSteps,
      suggestedSteps: MIN_SUGGESTED_STEPS,
      kind: "floor",
    };
  }
  if (passSteps > MAX_SUGGESTED_STEPS) {
    return {
      rows,
      effectiveBatch,
      passSteps,
      suggestedSteps: MAX_SUGGESTED_STEPS,
      kind: "cap",
    };
  }
  return {
    rows,
    effectiveBatch,
    passSteps,
    suggestedSteps: passSteps,
    kind: "pass",
  };
}
