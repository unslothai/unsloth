// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import {
  type HostClass,
  classifyHost,
} from "@/features/model-picker/components/model-selector/host-artifact-policy";
import { type SlowMediaRows, normalizeSlowMediaRows } from "@/lib/slow-media-rows";
import { gpuOnCard } from "@/lib/media-load-cards";
import { useMemo } from "react";
import { useGpuInfo } from "./use-gpu-info";

/** `card`: the one an image or video load takes (`useMediaLoadCards`); without it, what every card can do. */
export function useHostClass(card?: number | null): HostClass {
  const gpu = gpuOnCard(useGpuInfo(), card);
  const deviceType = usePlatformStore((s) => s.deviceType);
  const appleSilicon = usePlatformStore((s) => s.appleSilicon);
  return useMemo(
    () =>
      classifyHost({
        deviceType,
        deviceBackend: gpu.backend,
        budgetKnown: gpu.budgetKnown,
        denseQuantSupported: gpu.denseQuantSupported,
        appleSilicon,
      }),
    [deviceType, appleSilicon, gpu.backend, gpu.budgetKnown, gpu.denseQuantSupported],
  );
}

export function useNvfp4Diffusion(): boolean {
  return useGpuInfo().nvfp4Diffusion;
}

/** Whether /api/system answered, so a false useNvfp4Diffusion() is not just the unloaded default. */
export function useNvfp4DiffusionKnown(): boolean {
  return useGpuInfo().budgetKnown;
}

export function useDenseQuantSchemes(card?: number | null): readonly string[] {
  return gpuOnCard(useGpuInfo(), card).denseQuantSchemes;
}

export function useSlowMediaRows(card?: number | null): SlowMediaRows {
  return normalizeSlowMediaRows(gpuOnCard(useGpuInfo(), card).slowMediaRows);
}
