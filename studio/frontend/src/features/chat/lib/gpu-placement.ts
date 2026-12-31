// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// -1 = Auto: llama.cpp --fit sizes layers and context.
export const GPU_LAYERS_AUTO = -1;

export function moeCpuOffloadApplies(gpuLayers: number): boolean {
  return gpuLayers > 0;
}

let cardCount = 0;
let plansAutoLayers = true;

/** Mirrors _gpu_card_count: an integrated GPU beside a discrete one is not used. */
export function noteGpuCards(
  devices:
    | readonly { shared_memory?: boolean; unified_memory?: boolean }[]
    | null
    | undefined,
  plansManualAutoLayers = true,
): void {
  plansAutoLayers = plansManualAutoLayers;
  if (!devices?.length) return;
  const discrete = devices.filter((d) => !d.shared_memory && !d.unified_memory);
  cardCount = discrete.length || devices.length;
}

/**
 * On one GPU the server plans Manual with GPU Layers on Auto as Default, and says so in its
 * status, unless UNSLOTH_PLAN_MANUAL_AUTO_LAYERS=0. On several it stays Manual, which uses all
 * of them where Default takes the fewest.
 */
export function plannedGpuMemoryMode(
  mode: "auto" | "manual",
  gpuLayers: number,
  gpuIds?: readonly number[] | null,
): "auto" | "manual" {
  if (mode !== "manual" || gpuLayers >= 0 || !plansAutoLayers) return mode;
  return (gpuIds?.length || cardCount) > 1 ? mode : "auto";
}

/** 0, as undefined means resident nCpuMoe. */
export function gpuLayersPatch(gpuLayers: number): {
  gpuLayers: number;
  tensorSplit?: null;
  nCpuMoe?: number;
} {
  if (gpuLayers < 0) return { gpuLayers, tensorSplit: null };
  if (gpuLayers === 0) return { gpuLayers, nCpuMoe: 0 };
  return { gpuLayers };
}

export const DEFAULT_GPU_PLACEMENT: {
  gpuMemoryMode: "auto" | "manual";
  gpuLayers: number;
  nCpuMoe: number;
  splitRatio: number[] | null;
} = { gpuMemoryMode: "auto", gpuLayers: GPU_LAYERS_AUTO, nCpuMoe: 0, splitRatio: null };

export const CPU_FALLBACK_REASONS = [
  "vulkan_startup_crash",
  "vulkan_no_device",
  "vulkan_startup_stall",
] as const;

export type CpuFallbackReason = (typeof CPU_FALLBACK_REASONS)[number];

export function isCpuFallbackReason(
  value: unknown,
): value is CpuFallbackReason {
  return (CPU_FALLBACK_REASONS as readonly unknown[]).includes(value);
}

export function shouldHydrateGpuPlacementControls(
  cpuFallbackReason: CpuFallbackReason | null | undefined,
): boolean {
  return !isCpuFallbackReason(cpuFallbackReason);
}

export function resolveComparePlacement(
  own: { gpuMemoryMode?: "auto" | "manual"; gpuLayers?: number },
  shared: { gpuMemoryMode: "auto" | "manual"; gpuLayers: number },
  treatAsDiffusion: boolean,
): { gpuMemoryMode: "auto" | "manual"; gpuLayers: number } {
  return {
    gpuMemoryMode:
      own.gpuMemoryMode ?? (treatAsDiffusion ? "auto" : shared.gpuMemoryMode),
    gpuLayers:
      own.gpuLayers ?? (treatAsDiffusion ? GPU_LAYERS_AUTO : shared.gpuLayers),
  };
}

export function shouldPinDiffusionPlacement(
  targetIsGguf: boolean,
  isDiffusion: boolean | undefined,
  diffusionUnknown: boolean,
): boolean {
  if (!targetIsGguf) return false;
  return isDiffusion === true || diffusionUnknown;
}

export function recoverDroppedDiffusionSplit(
  isDiffusion: boolean | undefined,
  mode: "auto" | "manual",
  requestedNgl: number | null | undefined,
): number | null {
  if (isDiffusion !== true || mode === "manual") return null;
  return requestedNgl ?? null;
}

export function resolveStagedDiffusionClassification(
  knownDiffusion: boolean | undefined,
  staged:
    | { isDiffusion?: boolean; diffusionUnknown?: boolean }
    | null
    | undefined,
): boolean | undefined {
  if (knownDiffusion) return true;
  if (staged == null || staged.diffusionUnknown) return undefined;
  return staged.isDiffusion;
}
