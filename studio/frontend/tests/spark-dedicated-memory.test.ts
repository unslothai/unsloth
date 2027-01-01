// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { gpuMemoryDisplay } from "../src/hooks/gpu-memory-display.ts";
import { carveOutVramGb, resolveFreeGpuCapacityGb } from "../src/hooks/gpu-vram.ts";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import { classifyGgufFit } from "../src/lib/gguf-fit.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const GiB = 1024 ** 3;

let snapshot: unknown = null;
const hooks = loadWithStubs<typeof GpuHooks>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  {
    react: {
      useState: (initial: unknown) => [
        typeof initial === "function" ? initial() : initial,
        () => {},
      ],
      useEffect: () => {},
      useMemo: (read: () => unknown) => read(),
    },
    "./use-system": { getCachedSystemInfo: () => snapshot },
    "@/lib/media-offers": { mediaAnswerOfPc: (_raw: unknown, slowRows: unknown) => ({ offers: null, slowRows }), normalizeMediaOffers: () => null },
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

function gpuOf(device: Record<string, unknown>, memory: Record<string, number>, backend = "cuda") {
  const gpu = { available: true, backend, devices: [device] };
  snapshot = { status: "ready", device_backend: backend, gpu, inference_gpu: gpu, memory };
  return hooks.useInferenceGpuInfo();
}

const ram = { total_gb: 63.98, available_gb: 44.44 };
const spark = {
  index: 0,
  index_kind: "physical",
  name: "NVIDIA RTX Spark N1X",
  memory_total_gb: 109.72,
  shared_memory: true,
  unified_memory: true,
  shared_memory_host_backed_gb: 47.22,
  vram_dedicated_gb: 62.5,
  vram_used_gb: 0.96,
  vram_free_gb: 46,
};
const { vram_dedicated_gb: _none, ...rest } = spark;
const sparkBefore = {
  ...rest,
  shared_memory_host_backed_gb: 109.72,
  vram_used_gb: 19.54,
  vram_free_gb: 90.18,
};

const fitOf = (gpu: ReturnType<typeof gpuOf>, sizeGib: number) =>
  classifyGgufFit(sizeGib * GiB, {
    gpuGb: gpu.maxDeviceMemoryGb,
    systemRamGb: gpu.systemRamAvailableGb,
    unifiedLoadBudgetGb: gpu.unifiedLoadBudgetGb,
  });

test("the header names the dedicated memory", () => {
  const gpu = gpuOf(spark, ram);
  assert.equal(gpu.dedicatedMemoryTotalGb, 62.5);
  assert.equal(gpu.memorySharedGb, 47.22);
  assert.equal(gpuOf(sparkBefore, ram).dedicatedMemoryTotalGb, 0);
});

test("a 38 GB quant fits, and a load Windows cannot back is still marked", () => {
  const before = gpuOf(sparkBefore, ram);
  assert.equal(before.unifiedLoadBudgetGb, 22.25);
  assert.equal(fitOf(before, 38e9 / GiB), "marginal");
  const gpu = gpuOf(spark, ram);
  assert.equal(gpu.unifiedLoadBudgetGb, 46);
  assert.equal(gpu.unifiedLoadCeilingGb, 46.75);
  assert.equal(fitOf(gpu, 38e9 / GiB), "fits");
  assert.equal(fitOf(gpu, 60), "marginal");
});

test("a loaded model is credited only when the load replaces it", () => {
  const loaded = gpuOf({ ...spark, vram_used_gb: 40.96, vram_free_gb: 6 }, ram);
  assert.equal(loaded.unifiedLoadCeilingGb, 46.75);
  assert.equal(loaded.unifiedLoadBudgetGb, 6);
  assert.equal(fitOf(loaded, 30), "marginal");
});

test("an unread card falls back to the dedicated memory and the free RAM", () => {
  const { vram_used_gb: _u, vram_free_gb: _f, ...unread } = spark;
  assert.equal(gpuOf(unread, ram).unifiedLoadBudgetGb, 84.75);
});

test("Settings shows the card, not the RAM in use", () => {
  assert.deepEqual(carveOutVramGb([spark], 0.96, null), {
    totalGb: 62.5,
    freeGb: 61.54,
    borrowableGb: 47.22,
  });
  assert.equal(gpuMemoryDisplay({ available: true, devices: [spark] }).usageDevices.length, 1);
});

test("the memory estimate of a model counts the dedicated memory as free", () => {
  const freeOf = (device: object) =>
    resolveFreeGpuCapacityGb({
      devices: [
        {
          index: 0,
          memoryTotalGb: 109.72,
          memoryFreeGb: 60,
          memoryFreeKnown: true,
          sharedMemory: true,
          unifiedMemory: true,
          sharedMemoryHostBackedGb: 47.22,
          ...device,
        },
      ],
      budgetFraction: 0.97,
      unifiedMemory: true,
      unifiedPoolReportedAsGpuMemory: false,
      usableSystemRamGb: 42.44,
      systemRamReserveDeficitGb: 0,
      systemRamAvailableKnown: true,
    }).gb;
  assert.equal(freeOf({ dedicatedMemoryReported: true }), 56.71);
  assert.equal(freeOf({}), 42.44);
});

test("a DGX Spark and a Strix Halo keep their budgets", () => {
  const dgx = {
    ...sparkBefore,
    memory_total_gb: 121.69,
    shared_memory_host_backed_gb: 121.69,
    vram_used_gb: 6,
    vram_free_gb: 115.69,
  };
  const dgxGpu = gpuOf(dgx, { total_gb: 121.69, available_gb: 115.69 });
  assert.equal(dgxGpu.unifiedLoadBudgetGb, 91.25);
  assert.equal(dgxGpu.dedicatedMemoryTotalGb, 0);
  const strix = {
    ...sparkBefore,
    memory_total_gb: 107.92,
    shared_memory_host_backed_gb: 12.1,
    vram_used_gb: 60,
    vram_free_gb: 47.92,
  };
  const strixGpu = gpuOf(strix, { total_gb: 31.6, available_gb: 20 }, "rocm");
  assert.equal(strixGpu.unifiedLoadBudgetGb, 94);
});
