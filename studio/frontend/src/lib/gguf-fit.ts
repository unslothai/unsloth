// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
  budgetFraction?: number;
  gpuCount?: number;
  unifiedLoadBudgetGb?: number | null;
  audioCppCardGb?: number;
}

/** Matches _CTX_FIT_VRAM_FRACTION (#5106). */
export { DEFAULT_VRAM_BUDGET_FRACTION as VRAM_HEADROOM_RATIO } from "./memory/thresholds.ts";
import { DEFAULT_VRAM_BUDGET_FRACTION } from "./memory/thresholds.ts";
/** llama_cpp.py _VRAM_FLOOR_RESERVE_MIB, max 3% of card. */
const VRAM_RESERVE_FLOOR_GB = 512 / 1024;
const ACTIVATIONS_RATIO = 0.15;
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
  const fraction =
    typeof budgetFraction === "number" &&
    Number.isFinite(budgetFraction) &&
    budgetFraction > 0 &&
    budgetFraction <= 1
      ? budgetFraction
      : DEFAULT_VRAM_BUDGET_FRACTION;
  // Mirrors _vram_usable_mib and _select_gpus.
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
    return typeof unifiedLoadBudgetGb === "number" &&
      unifiedLoadBudgetGb >= 0 &&
      required > unifiedLoadBudgetGb
      ? "marginal"
      : "fits";
  }
  // Raw VRAM: tier only warns.
  if (required <= gpuGb) return "marginal";
  if (unifiedLoadBudgetGb != null && unifiedLoadBudgetGb >= 0) return "oom";
  const combined = budget + (systemRamGb ?? 0);
  if (required <= combined) return "partial";
  return "oom";
}

export interface GgufVariantSizes {
  size_bytes: number;
  download_size_bytes?: number;
  lookup_table_bytes?: number;
  estimated_resident_gb?: number | null;
}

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
  // 0: it runs on a card PyTorch does not use, so this card's size says nothing.
  if (residentGb == null || !(residentGb >= 0) || !(gpuGb > 0)) return null;
  return residentGb <= gpuGb ? "fits" : "oom";
}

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

export function ggufVariantFitSizeBytes(variant: GgufVariantSizes): number {
  return Math.max(variant.size_bytes, variant.download_size_bytes ?? 0);
}

export function ggufVariantLookupTableBytes(variant: GgufVariantSizes): number {
  const table = Number(variant.lookup_table_bytes ?? 0);
  if (!Number.isFinite(table) || table <= 0) return 0;
  return Math.min(table, ggufVariantFitSizeBytes(variant));
}

export function classifyGgufFitWithLookupTables(
  fitOf: (sizeBytes: number) => GgufFitClass,
  variant: GgufVariantSizes,
): GgufFitClass {
  const size = ggufVariantFitSizeBytes(variant);
  const full = fitOf(size);
  const table = ggufVariantLookupTableBytes(variant);
  if (table <= 0) return full;
  // llama.cpp keeps lookup tables in host RAM.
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
