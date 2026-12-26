// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const PARALLEL_MODES = [
  "single",
  "layer_split",
  "ddp",
  "fsdp2",
  "tp",
  "pp",
  "cp",
  "ep",
  "custom",
] as const;

export type ParallelMode = (typeof PARALLEL_MODES)[number];

export type ParallelModeChoice = ParallelMode | "auto";

export interface ParallelModeAvailability {
  mode: ParallelModeChoice;
  available: boolean;
  reason: string | null;
  minGpus: number;
}

export interface ParallelGpu {
  index: number;
  name: string;
  totalGb: number | null;
  freeGb: number | null;
}

export interface ParallelCapabilities {
  multiProcess: boolean;
  multiProcessReason: string | null;
  gpus: ParallelGpu[];
  modes: ParallelModeAvailability[];
  /** Layout axes this install can train with Offload layers; only DDP when the backend does not say. */
  offloadAxes: string[];
}

export interface ParallelPlanError {
  code: string | null;
  message: string;
  alternative: string | null;
}

export interface ParallelPlan {
  mode: ParallelMode;
  worldSize: number;
  gpuIds: number[];
  spec: string | null;
  reason: string | null;
  perGpuGb: number | null;
  warnings: string[];
  notes: string[];
  modes: ParallelModeAvailability[];
  error: ParallelPlanError | null;
}

export interface RunParallelInfo {
  mode: ParallelMode;
  worldSize: number;
  gpuIds: number[];
  spec: string | null;
}

export interface ParallelOverride {
  enabled: boolean;
  mode: ParallelModeChoice;
  /** null = every detected GPU. */
  gpuIds: number[] | null;
  spec: string;
  rowShardedEmbedding?: boolean;
}

export interface ParallelRequestFields {
  parallel_mode?: ParallelModeChoice;
  parallel_spec?: string;
  gpu_ids?: number[];
  fsdp2_row_sharded_embedding?: boolean;
}
