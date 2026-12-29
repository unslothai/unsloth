// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingMethod } from "@/types/training";


/** Above 0.5: fp16 layers and bnb metadata. */
export const BNB_4BIT_LOADING_BYTES = 0.9;

export const LOADING_OVERHEAD_GB = 1.4;

export type VramFitStatus = "fits" | "tight" | "exceeds";

export const FP16_LOADING_BYTES = 2.0;

function usesQuantizedLoading(
  method: TrainingMethod,
  modelId?: string,
): boolean {
  if (method === "qlora") return true;
  return method === "cpt" && (modelId ?? "").toLowerCase().includes("4bit");
}

export function estimateLoadingVram(
  totalParams: number,
  method: TrainingMethod = "qlora",
  modelId?: string,
): number {
  const bytesPerParam = usesQuantizedLoading(method, modelId)
    ? BNB_4BIT_LOADING_BYTES
    : FP16_LOADING_BYTES;
  const gb = (totalParams / 1e9) * bytesPerParam + LOADING_OVERHEAD_GB;
  return Math.round(gb * 10) / 10;
}

export function checkVramFit(
  requiredGb: number,
  availableGb: number,
): VramFitStatus {
  if (availableGb <= 0) return requiredGb <= 0 ? "fits" : "exceeds";
  const ratio = requiredGb / availableGb;
  if (ratio <= 0.75) return "fits";
  if (ratio <= 1.0) return "tight";
  return "exceeds";
}

export interface ModelVramMapInput {
  id: string;
  totalParams?: number;
  /** RAM for offload; unset if the run cannot offload. */
  offloadRamGb?: number;
}

export type TrainFitStatus = VramFitStatus | "offload";

export interface ModelVramMapEntry {
  est: number;
  status: TrainFitStatus | null;
}

export function buildModelVramMap(
  models: ModelVramMapInput[],
  method: TrainingMethod,
  gpu: { available: boolean; memoryTotalGb: number },
): Map<string, ModelVramMapEntry> {
  const map = new Map<string, ModelVramMapEntry>();
  for (const model of models) {
    if (!model.totalParams) {
      map.set(model.id, { est: 0, status: null });
      continue;
    }

    const est = estimateLoadingVram(model.totalParams, method, model.id);
    const fit = gpu.available ? checkVramFit(est, gpu.memoryTotalGb) : null;
    const status =
      fit === "exceeds" &&
      est <= gpu.memoryTotalGb + (model.offloadRamGb ?? 0)
        ? "offload"
        : fit;
    map.set(model.id, { est, status });
  }
  return map;
}
