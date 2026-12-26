// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Budget must match gguf-fit.ts and `_select_gpus`. */

import {
  DEFAULT_VRAM_BUDGET_FRACTION,
  PRESSURE_CRITICAL_PCT,
  PRESSURE_HIGH_PCT,
} from "./memory/thresholds.ts";

const BYTES_PER_GB = 1024 ** 3;

export interface ModelMemoryInput {
  weightsBytes?: number | null;
  kvBytes?: number | null;
  specBytes?: number | null;
  computeBytes?: number | null;
  gpuTotalBytes?: number | null;
  gpuFloorBytes?: number | null;
  specFixedBytes?: number | null;
  gpuGb?: number | null;
  nCtx?: number | null;
  budgetFraction?: number | null;
  /** Auto-fitted KV is an upper bound, so never OOM on it. */
  contextIsAutoFitted?: boolean | null;
}

export type ModelMemoryPressure = "normal" | "high" | "critical";

export {
  PRESSURE_HIGH_PCT,
  PRESSURE_CRITICAL_PCT,
} from "./memory/thresholds.ts";

export type ModelMemoryStatus =
  | "unknown"
  | "fits"
  | "context-exceeds"
  | "model-exceeds";

export interface ModelMemorySegments {
  status: ModelMemoryStatus;
  budgetGb: number;
  modelGb: number;
  kvGb: number;
  specGb: number;
  totalGb: number;
  modelPct: number;
  kvPct: number;
  specPct: number;
  kvBytesPerToken: number;
  fillPct: number;
  pressure: ModelMemoryPressure;
}

const EMPTY: ModelMemorySegments = {
  status: "unknown",
  budgetGb: 0,
  modelGb: 0,
  kvGb: 0,
  specGb: 0,
  totalGb: 0,
  modelPct: 0,
  kvPct: 0,
  specPct: 0,
  kvBytesPerToken: 0,
  fillPct: 0,
  pressure: "normal",
};

export function memoryBarWeightsBytes(
  estimate:
    | {
        weightsBytes?: number | null;
        lookupTableBytes?: number | null;
        lookupTableOnDisk?: boolean | null;
      }
    | undefined,
  source: { sizeBytes?: number | null; lookupTableBytes?: number | null } | undefined,
): number | null | undefined {
  if (estimate?.weightsBytes != null) {
    const resident = estimate.lookupTableOnDisk ? 0 : (estimate.lookupTableBytes ?? 0);
    return Math.max(0, estimate.weightsBytes - resident);
  }
  const size = source?.sizeBytes;
  return size == null ? size : Math.max(0, size - (source?.lookupTableBytes ?? 0));
}

function toGb(bytes?: number | null): number {
  return bytes && bytes > 0 ? bytes / BYTES_PER_GB : 0;
}

export function computeModelMemory(
  input: ModelMemoryInput,
): ModelMemorySegments {
  if (
    [
      input.weightsBytes,
      input.kvBytes,
      input.specBytes,
      input.computeBytes,
      input.gpuTotalBytes,
      input.gpuFloorBytes,
      input.specFixedBytes,
      input.gpuGb,
      input.nCtx,
      input.budgetFraction,
    ].some((value) => typeof value === "number" && !Number.isFinite(value))
  ) {
    return EMPTY;
  }
  const gpuGb = input.gpuGb ?? 0;
  const modelGb = toGb(input.weightsBytes);
  if (gpuGb <= 0 || modelGb <= 0) return EMPTY;
  if (input.gpuTotalBytes === 0) return EMPTY;

  // Matches the loader's _CTX_FIT_VRAM_FRACTION.
  const fraction =
    input.budgetFraction && input.budgetFraction > 0
      ? input.budgetFraction
      : DEFAULT_VRAM_BUDGET_FRACTION;
  const budgetGb = gpuGb * fraction;
  const kvGb = toGb(input.kvBytes) + toGb(input.computeBytes);
  const specGb = toGb(input.specBytes);
  const segmentSumGb = modelGb + kvGb + specGb;
  // Not `||`: zero means fully on CPU.
  const totalGb =
    input.gpuTotalBytes == null ? segmentSumGb : toGb(input.gpuTotalBytes);

  const specFixedGb = toGb(input.specFixedBytes);
  const irreducibleGb =
    input.gpuFloorBytes == null
      ? modelGb + specFixedGb
      : toGb(input.gpuFloorBytes);
  const status: ModelMemoryStatus =
    irreducibleGb > budgetGb
      ? "model-exceeds"
      : totalGb > budgetGb && !input.contextIsAutoFitted
        ? "context-exceeds"
        : "fits";

  const modelPct = Math.min(100, (modelGb / budgetGb) * 100);
  const kvPct = Math.min(100 - modelPct, (kvGb / budgetGb) * 100);
  const specPct = Math.min(100 - modelPct - kvPct, (specGb / budgetGb) * 100);

  const nCtx = input.nCtx && input.nCtx > 0 ? input.nCtx : 0;
  const kvBytesPerToken =
    nCtx > 0 && input.kvBytes && input.kvBytes > 0 ? input.kvBytes / nCtx : 0;

  const autoFitted = Boolean(input.contextIsAutoFitted);
  const pressureGb =
    autoFitted && input.gpuFloorBytes != null
      ?
        Math.min(irreducibleGb, totalGb)
      : autoFitted
        ? Math.min(totalGb, budgetGb)
        : totalGb;
  const fillPct = (pressureGb / budgetGb) * 100;
  const pressure: ModelMemoryPressure =
    fillPct >= PRESSURE_CRITICAL_PCT
      ? "critical"
      : fillPct >= PRESSURE_HIGH_PCT
        ? "high"
        : "normal";

  return {
    status,
    budgetGb,
    modelGb,
    kvGb,
    specGb,
    kvPct,
    specPct,
    kvBytesPerToken,
    totalGb,
    modelPct,
    fillPct,
    pressure,
  };
}

export const PLACEMENT_OWNING_ARGS = [
  // _GPU_LAYER_FLAGS and _FIT_FLAGS
  "--gpu-layers",
  "-ngl",
  "--n-gpu-layers",
  "--fit",
  "-fit",
  // _DEVICE_FLAGS
  "--device",
  "-dev",
  "--main-gpu",
  "-mg",
  "--tensor-split",
  "-ts",
  "--split-mode",
  "-sm",
  "--n-cpu-moe",
  "-ncmoe",
  "--cpu-moe",
  "-cmoe",
  "--override-tensor",
  "-ot",
  "--no-kv-offload",
  "-nkvo",
  // _DRAFT_GPU_LAYER_FLAGS and drafter device pin.
  "--spec-draft-ngl",
  "-ngld",
  "--gpu-layers-draft",
  "--n-gpu-layers-draft",
  "--spec-draft-device",
  "--mmproj-offload",
  "--no-mmproj-offload",
];

export const KV_SHAPING_ARGS = [
  "--swa-full",
  "--flash-attn",
  "-fa",
  "--spec-type",
  "--spec-default",
  "--spec-draft-n-max",
  "--draft-max",
  "--draft-min",
  "--spec-draft-type-k",
  "--cache-type-k-draft",
  "-ctkd",
  "--spec-draft-type-v",
  "--cache-type-v-draft",
  "-ctvd",
  "--kv-unified",
  "-kvu",
  "--ctx-size",
  "-c",
  "--parallel",
  "-np",
  "--batch-size",
  "-b",
  "--ubatch-size",
  "-ub",
  "--cache-type-k",
  "-ctk",
  "--cache-type-v",
  "-ctv",
  "--ctx-checkpoints",
  "-ctxcp",
  "--swa-checkpoints",
];

export const RESIDENT_ADDING_ARGS = [
  "--model-draft",
  "--spec-draft-model",
  "-md",
  "--spec-draft-hf",
  "-hfd",
  "-hfrd",
  "--hf-repo-draft",
  "--lora",
  "--lora-scaled",
  "--control-vector",
  "--control-vector-scaled",
  "--mmproj",
  "-mm",
  "--model-draft",
  "-md",
  "--spec-draft-hf",
];

export function extraArgsAddResidentFiles(
  args: string[] | null | undefined,
): boolean {
  if (!args || args.length === 0) return false;
  return args.some((arg) => RESIDENT_ADDING_ARGS.includes(flagName(arg)));
}

export function extraArgsShapeKvCache(
  args: string[] | null | undefined,
): boolean {
  if (!args || args.length === 0) return false;
  return args.some((arg) => KV_SHAPING_ARGS.includes(flagName(arg)));
}

/** Mirrors the backend's `_flag_name`. */
function flagName(arg: unknown): string {
  const token = String(arg ?? "").trim();
  if (!token.startsWith("-")) return "";
  const name = token.split("=")[0];
  return name.startsWith("--") ? name.replace(/_/g, "-") : name;
}

export function extraArgsOwnPlacement(
  args: string[] | null | undefined,
): boolean {
  if (!args?.length) return false;
  return args.some((raw) => PLACEMENT_OWNING_ARGS.includes(flagName(raw)));
}

export interface EstimateCacheKeyParts {
  repoId: string;
  quant: string;
  sizeBytes?: number | null;
  nCtx?: number | null;
  kvCacheDtype?: string | null;
  speculativeType?: string | null;
  nParallel?: number | null;
  specDraftNMax?: number | null;
  specDraftCacheType?: string | null;
  ctxCheckpoints?: number | null;
  disableVision?: boolean | null;
  nBatch?: number | null;
  nUbatch?: number | null;
  tensorParallel?: boolean | null;
}

/** Every request field must be in the key. */
export function estimateCacheKey(parts: EstimateCacheKeyParts): string {
  return [
    parts.repoId,
    parts.quant,
    parts.sizeBytes ?? "",
    parts.nCtx ?? "native",
    parts.kvCacheDtype ?? "",
    parts.speculativeType ?? "",
    parts.nParallel && parts.nParallel > 0 ? parts.nParallel : "server-default",
    parts.specDraftNMax ?? "default",
    parts.specDraftCacheType ?? "",
    parts.ctxCheckpoints ?? "default",
    parts.disableVision ? "novision" : "",
    parts.nBatch ?? "default",
    parts.nUbatch ?? "default",
    parts.tensorParallel ? "tp" : "",
  ].join("\x00");
}

/** Unsizable requests get 200 with all nulls. */
export function estimateIsUnsized(estimate: {
  kvBytes: number | null;
  weightsBytes: number | null;
  specBytes: number | null;
}): boolean {
  return (
    estimate.kvBytes === null &&
    estimate.weightsBytes === null &&
    estimate.specBytes === null
  );
}

export { formatKvRate } from "./memory/format.ts";

export { formatGiB as formatMemoryGb } from "./memory/format.ts";
