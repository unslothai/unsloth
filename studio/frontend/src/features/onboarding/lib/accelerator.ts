// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type TorchHardware = {
  gpuName: string | null;
  vramTotalGb: number | null;
  gpus: readonly {
    name: string | null;
    vramTotalGb: number | null;
    unifiedMemory?: boolean;
  }[];
};

export type InferenceGpu = {
  available: boolean;
  name: string;
  dedicatedMemoryTotalGb: number;
  deviceCount: number;
  unifiedMemory: boolean;
};

export type Accelerator = {
  gpuName: string | null;
  gpuCount: number;
  vramGb: number | null;
  unifiedMemory: boolean;
};

/** Torch's GPU, else the one llama.cpp runs chat on: a CPU-torch host with a Vulkan build still has a GPU. */
export function onboardingAccelerator(
  hardware: TorchHardware,
  inference: InferenceGpu,
  appleSilicon: boolean,
): Accelerator {
  const primary = hardware.gpus[0];
  const torchName = hardware.gpuName ?? primary?.name ?? null;
  if (
    torchName !== null ||
    appleSilicon ||
    !inference.available ||
    inference.deviceCount === 0
  ) {
    return {
      gpuName: torchName,
      gpuCount: hardware.gpus.length,
      vramGb: hardware.vramTotalGb ?? primary?.vramTotalGb ?? null,
      unifiedMemory: appleSilicon || primary?.unifiedMemory === true,
    };
  }
  return {
    gpuName: inference.name,
    gpuCount: inference.deviceCount,
    // An iGPU's budget is borrowed RAM, not VRAM.
    vramGb: inference.dedicatedMemoryTotalGb > 0 ? inference.dedicatedMemoryTotalGb : null,
    unifiedMemory: inference.unifiedMemory,
  };
}
