// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import { useGpuInfo, useInferenceGpuInfo } from "@/hooks/use-gpu-info";
import { gpuOnCard } from "@/lib/media-load-cards";
import { useCallback, useMemo } from "react";
import { type MediaGgufHost, vulkanMediaCardGb } from "../model-picker/components/model-selector/leading-gguf";
import { loadScopedGpu, withMediaLoadRam } from "../model-picker/components/model-selector/recommended-fit";

/** This PC as leadingMediaGguf reads it, for one repository. */
export function useMediaGgufHost(card?: number | null): (repoId: string) => MediaGgufHost {
  const gpu = useGpuInfo();
  const vulkanGpu = useInferenceGpuInfo();
  const isMac = usePlatformStore((s) => s.fetched && s.deviceType === "mac");
  const on = useMemo(() => loadScopedGpu(withMediaLoadRam(gpuOnCard(gpu, card)), true), [gpu, card]);
  const vulkanCardGb = vulkanMediaCardGb(gpu, vulkanGpu, isMac);
  return useCallback(
    (repoId) => ({
      gpuGb: on.available ? on.memoryTotalGb : 0,
      systemRamGb: on.systemRamAvailableGb,
      hostPooledMemory: on.loadDeviceSharesHostMemory,
      budgetKnown: on.budgetKnown,
      largestMediaGb: on.loadDeviceSharesHostMemory ? on.mediaGgufMaxGb?.[repoId.toLowerCase()] : undefined,
      isMac,
      vulkanCardGb,
    }),
    [on, isMac, vulkanCardGb],
  );
}
