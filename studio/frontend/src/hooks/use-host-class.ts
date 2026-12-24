// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import {
  type HostClass,
  classifyHost,
} from "@/features/model-picker/components/model-selector/host-artifact-policy";
import { useMemo } from "react";
import { useGpuInfo } from "./use-gpu-info";
import { useHardwareInfo } from "./use-hardware-info";

export function useHostClass(): HostClass {
  const gpu = useGpuInfo();
  const deviceType = usePlatformStore((s) => s.deviceType);
  const appleSilicon = usePlatformStore((s) => s.appleSilicon);
  const hardware = useHardwareInfo();
  const torchInstalled = hardware.loaded ? hardware.torch !== null : undefined;
  return useMemo(
    () =>
      classifyHost({
        deviceType,
        deviceBackend: gpu.backend,
        budgetKnown: gpu.budgetKnown,
        denseQuantSupported: gpu.denseQuantSupported,
        appleSilicon,
        torchInstalled,
      }),
    [
      deviceType,
      appleSilicon,
      gpu.backend,
      gpu.budgetKnown,
      gpu.denseQuantSupported,
      torchInstalled,
    ],
  );
}

export function useNvfp4Diffusion(): boolean {
  return useGpuInfo().nvfp4Diffusion;
}

/** Whether /api/system answered, so a false useNvfp4Diffusion() is not just the unloaded default. */
export function useNvfp4DiffusionKnown(): boolean {
  return useGpuInfo().budgetKnown;
}

export function useDenseQuantSchemes(): readonly string[] {
  return useGpuInfo().denseQuantSchemes;
}
