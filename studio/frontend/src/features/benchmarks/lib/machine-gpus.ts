// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { vramCards } from "../../../components/monitor-cards.ts";
import { gpuMemoryDisplay } from "../../../hooks/gpu-memory-display.ts";
import type { GpuDevice, SystemGpuInfo } from "../../../hooks/use-system";

/** The GPUs the page names and adds up, by the sidebar monitor's rule: beside a graphics card, a
 *  built-in GPU's "memory" is system RAM, so it counts for neither. */
export function machineGpus(gpu: SystemGpuInfo | null | undefined): {
  cards: GpuDevice[];
  totalGb: number;
  usedGb: number | null;
  shared: boolean;
} {
  const { sharedOnly, sharedDevices, usageDevices, usageGpu } =
    gpuMemoryDisplay(gpu);
  const { cards, totalGb, usedGb } = vramCards(
    sharedOnly ? sharedDevices : usageDevices,
    usageGpu,
  );
  return { cards, totalGb, usedGb, shared: sharedOnly };
}
