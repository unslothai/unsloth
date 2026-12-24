// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors llama_cpp.py `_select_gpus`, so the Hub card and chat picker cannot disagree. */

export type GgufFitClass =
  | "fits"
  | "marginal"
  | "partial"
  | "ram"
  | "streamed"
  | "oom";

export interface GgufFitInput {
  gpuGb?: number;
  systemRamGb?: number;
  /** Absent uses the shared default, not the whole card, so the badge matches the memory bar. */
  budgetFraction?: number;
  /** Only the reserve floor uses it; absent means one card. */
  gpuCount?: number;
  unifiedLoadBudgetGb?: number | null;
  /** `audioCppCardGb`, what audio.cpp estimates are judged on; absent means gpuGb is one card. */
  audioCppCardGb?: number;
}

/** Shared with the memory bar; the loader's `_CTX_FIT_VRAM_FRACTION`. 0.90 was tried and
 * reverted (#5106). Remaining badge/bar gaps come from the estimator, not this constant. */
export { DEFAULT_VRAM_BUDGET_FRACTION as VRAM_HEADROOM_RATIO } from "./memory/thresholds.ts";
import { DEFAULT_VRAM_BUDGET_FRACTION } from "./memory/thresholds.ts";
/** `_VRAM_FLOOR_RESERVE_MIB` (512 MiB) in llama_cpp.py, capped at 3% of the card. */
const VRAM_RESERVE_FLOOR_GB = 512 / 1024;
/** GGUF weights are file size; runtime activations add roughly this fraction. */
const ACTIVATIONS_RATIO = 0.15;
/** Flat KV/context allowance at a typical 4K window. */
const CONTEXT_OVERHEAD_GB = 1.0;

export function requiredGgufMemoryGb(
  sizeBytes: number,
  contextOverheadGb = CONTEXT_OVERHEAD_GB,
): number {
  const sizeGb = sizeBytes / 1024 ** 3;
  return sizeGb * (1 + ACTIVATIONS_RATIO) + contextOverheadGb;
}

export function classifyGgufFit(
  sizeBytes: number,
  {
    gpuGb,
    systemRamGb,
    budgetFraction,
    gpuCount,
    unifiedLoadBudgetGb,
  }: GgufFitInput,
): GgufFitClass {
  const required = requiredGgufMemoryGb(sizeBytes);
  if (!gpuGb || gpuGb <= 0) {
    return required <= (systemRamGb ?? 0) ? "ram" : "oom";
  }
  // A 0 or non-finite fraction would score every quant as an overage.
  const fraction =
    typeof budgetFraction === "number" &&
    Number.isFinite(budgetFraction) &&
    budgetFraction > 0 &&
    budgetFraction <= 1
      ? budgetFraction
      : DEFAULT_VRAM_BUDGET_FRACTION;
  // Mirrors `_vram_usable_mib`: reserve is max((1 - frac) * total, min(512 MiB, 3%)), charged per
  // card since `_select_gpus` sums per device.
  const cards =
    typeof gpuCount === "number" && Number.isFinite(gpuCount) && gpuCount >= 1
      ? Math.floor(gpuCount)
      : 1;
  const reserveFloorGb =
    cards *
    Math.min(
      VRAM_RESERVE_FLOOR_GB,
      (1 - DEFAULT_VRAM_BUDGET_FRACTION) * (gpuGb / cards),
    );
  const budget = gpuGb - Math.max((1 - fraction) * gpuGb, reserveFloorGb);
  if (required <= budget) {
    // A warning, not a refusal: llama.cpp still loads it with a shorter context or slower.
    return typeof unifiedLoadBudgetGb === "number" &&
      unifiedLoadBudgetGb >= 0 &&
      required > unifiedLoadBudgetGb
      ? "marginal"
      : "fits";
  }
  // Raw card size on purpose: this marginal band is over budget yet card-sized, and budget scoring
  // would make it unreachable; a warning tier, not a claim the load will be admitted.
  if (required <= gpuGb) return "marginal";
  // Spilled layers may use only the GPU budget, never the reserve (vram_budget_settings.py).
  // A Metal load budget describes the same physical pool as host RAM.
  if (unifiedLoadBudgetGb != null && unifiedLoadBudgetGb >= 0) return "oom";
  const combined = budget + (systemRamGb ?? 0);
  if (required <= combined) return "partial";
  return "oom";
}

/** Structural so this module stays below the features that own it. */
export interface GgufVariantSizes {
  size_bytes: number;
  download_size_bytes?: number;
  /** Lookup tables inside `size_bytes` llama.cpp reads lazily from disk; 0 on older backends. */
  lookup_table_bytes?: number;
  /** audio.cpp only: the GiB its load check requires. It loads whole on one GPU, never offloaded. */
  estimated_resident_gb?: number | null;
}

/** The card an audio.cpp load lands on: the largest GPU torch sees, the placement check's inventory
 *  (llama.cpp's can add Vulkan-only cards). 0 for a CPU RAM load, left to the llama.cpp rule. */
export function audioCppCardGb(
  gpu: { available: boolean; maxDeviceMemoryGb: number },
  cpuLoad = false,
): number {
  return gpu.available && !cpuLoad ? gpu.maxDeviceMemoryGb : 0;
}

export function audioCppResidentFit(
  residentGb: number | null | undefined,
  gpuGb: number,
): GgufFitClass | null {
  if (residentGb == null || !(residentGb > 0) || !(gpuGb > 0)) return null;
  return residentGb <= gpuGb ? "fits" : "oom";
}

/** An audio.cpp model row fits a card when any variant does, so its smallest variant decides. */
export function audioCppRowFit(
  row: {
    estimatedResidentGb?: number | null;
    smallestResidentGb?: number | null;
  },
  gpuGb: number,
): GgufFitClass | null {
  return audioCppResidentFit(
    row.smallestResidentGb ?? row.estimatedResidentGb,
    gpuGb,
  );
}

export function classifyVariantFitOnCard(
  fitOf: (sizeBytes: number) => GgufFitClass,
  variant: GgufVariantSizes,
  gpuGb: number,
): GgufFitClass {
  return (
    audioCppResidentFit(variant.estimated_resident_gb, gpuGb) ??
    classifyGgufFitWithLookupTables(fitOf, variant)
  );
}

/** The larger of `size_bytes` and `download_size_bytes` (companions like mmproj or a drafter).
 * Leans high; the offline path reports the total as weights and older backends as zero. */
export function ggufVariantFitSizeBytes(variant: GgufVariantSizes): number {
  return Math.max(variant.size_bytes, variant.download_size_bytes ?? 0);
}

export function ggufVariantLookupTableBytes(variant: GgufVariantSizes): number {
  const table = Number(variant.lookup_table_bytes ?? 0);
  if (!Number.isFinite(table) || table <= 0) return 0;
  return Math.min(table, ggufVariantFitSizeBytes(variant));
}

/** The bytes `classifyGgufFitWithLookupTables` reached `fit` with: without the tables, unless nothing fits. */
export function ggufVariantJudgedBytes(
  variant: GgufVariantSizes,
  fit: GgufFitClass,
): number {
  const size = ggufVariantFitSizeBytes(variant);
  return fit === "oom" ? size : size - ggufVariantLookupTableBytes(variant);
}

export function classifyGgufFitWithLookupTables(
  fitOf: (sizeBytes: number) => GgufFitClass,
  variant: GgufVariantSizes,
): GgufFitClass {
  const size = ggufVariantFitSizeBytes(variant);
  const full = fitOf(size);
  const table = ggufVariantLookupTableBytes(variant);
  if (table <= 0) return full;
  // llama.cpp keeps the tables in host memory, never in VRAM, so the GPU verdict is the rest.
  const rest = fitOf(size - table);
  if (full !== "oom") return rest;
  return rest === "oom" ? full : "streamed";
}

export function classifyGgufVariantFit(
  variant: GgufVariantSizes,
  input: GgufFitInput,
): GgufFitClass {
  return classifyVariantFitOnCard(
    (sizeBytes) => classifyGgufFit(sizeBytes, input),
    variant,
    input.audioCppCardGb ?? input.gpuGb ?? 0,
  );
}
