// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A non-Apple host-shared pool (Strix Halo, iGPU, DGX Spark) keeps the OS in the same memory, so a
// quant that only fits by eating the OS reserve reads `marginal`, not `fits` (#13947).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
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
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

/** Bytes whose `requiredGgufMemoryGb` (size * 1.15 + 1) is exactly `requiredGb`. */
const bytesRequiring = (requiredGb: number) => ((requiredGb - 1) / 1.15) * GiB;

type Gpu = ReturnType<typeof hooks.useInferenceGpuInfo>;

function inferenceOn(
  gpu: Record<string, unknown>,
  { totalGb = 125, availableGb = 118, deviceBackend = "rocm" } = {},
): Gpu {
  snapshot = {
    status: "ready",
    device_backend: deviceBackend,
    gpu,
    inference_gpu: gpu,
    memory: { total_gb: totalGb, available_gb: availableGb },
  };
  return hooks.useInferenceGpuInfo();
}

/** Linux ROCm Strix Halo, 128 GB: the torch row is the GTT pool, all host RAM. */
function strixHaloRocm(opts?: Parameters<typeof inferenceOn>[1]) {
  return inferenceOn(
    {
      available: true,
      backend: "rocm",
      devices: [
        {
          index: 0,
          index_kind: "physical",
          name: "AMD Radeon 8060S",
          memory_total_gb: 120,
          unified_memory: true,
          shared_memory: true,
          shared_memory_host_backed_gb: 120,
        },
      ],
    },
    opts,
  );
}

/** The reporter's runtime: llama.cpp Vulkan, whose iGPU row is free memory less 1 GiB. */
function strixHaloVulkan() {
  return inferenceOn({
    available: true,
    backend: "vulkan",
    index_kind: "vulkan",
    devices: [
      {
        index: 0,
        index_kind: "vulkan",
        name: "AMD Radeon 8060S (RADV GFX1151)",
        memory_total_gb: 117,
        vram_free_gb: 117,
        shared_memory: true,
      },
    ],
  });
}

function fitOn(gpu: Gpu, requiredGb: number, ceiling = false) {
  return classifyGgufFit(bytesRequiring(requiredGb), {
    gpuGb: gpu.memoryTotalGb,
    systemRamGb: gpu.systemRamAvailableGb,
    gpuCount: gpu.deviceCount,
    unifiedLoadBudgetGb: ceiling
      ? gpu.unifiedLoadCeilingGb
      : gpu.unifiedLoadBudgetGb,
  });
}

test("a ROCm Strix Halo pool keeps max(2 GiB, 20%) for the OS", () => {
  const gpu = strixHaloRocm();
  assert.equal(gpu.memoryTotalGb, 120);
  // min(120 pool, 118 free - 24) = 94.
  assert.equal(gpu.unifiedLoadBudgetGb, 94);
  assert.equal(gpu.unifiedLoadCeilingGb, 94);
  assert.equal(fitOn(gpu, 80), "fits");
  // Inside the 97% VRAM Budget (116.4 GiB) but into the OS reserve: a warning, not "fits".
  assert.equal(fitOn(gpu, 110), "marginal");
  // Past the pool is unchanged.
  assert.notEqual(fitOn(gpu, 130), "fits");
  assert.notEqual(fitOn(gpu, 130), "marginal");
});

test("the Vulkan iGPU row the reporter loads through gets the same reserve", () => {
  const gpu = strixHaloVulkan();
  // min(117, 118 - 117 * 0.2 = 94.6), floored to 0.25 GiB.
  assert.equal(gpu.unifiedLoadBudgetGb, 94.5);
  assert.equal(fitOn(gpu, 80), "fits");
  assert.equal(fitOn(gpu, 110), "marginal");
});

test("a GTT pool capped below RAM leaves the OS its room outside the pool", () => {
  // DevLab Strix Halo, 100 GiB GTT on 128 GB: min(100.5, 0.5 + 120 free - 20.1) = 100.4, not 100.5 - 20.
  const gpu = inferenceOn(
    {
      available: true,
      backend: "rocm",
      devices: [
        {
          index: 0,
          name: "AMD Radeon 8060S",
          memory_total_gb: 100.5,
          unified_memory: true,
          shared_memory: true,
          shared_memory_host_backed_gb: 100,
        },
      ],
    },
    { totalGb: 125, availableGb: 120 },
  );
  assert.equal(gpu.unifiedLoadBudgetGb, 100.25);
  assert.equal(fitOn(gpu, 90), "fits");
});

test("free memory held elsewhere narrows the budget, and an unload is never credited", () => {
  const gpu = strixHaloRocm({ availableGb: 18 });
  // 18 free - 24 reserve: nothing left, never negative.
  assert.equal(gpu.unifiedLoadBudgetGb, 0);
  assert.equal(gpu.unifiedLoadCeilingGb, 0);
  assert.equal(fitOn(gpu, 50, true), "marginal");

  // vram_used_gb is system-wide on ROCm: other processes' share stays after Studio unloads.
  const withUsed = inferenceOn(
    {
      available: true,
      backend: "rocm",
      devices: [
        {
          index: 0,
          visible_ordinal: 0,
          name: "AMD Radeon 8060S",
          memory_total_gb: 120,
          unified_memory: true,
          shared_memory: true,
          shared_memory_host_backed_gb: 120,
          vram_used_gb: 60,
        },
      ],
    },
    { availableGb: 18 },
  );
  assert.equal(withUsed.unifiedLoadCeilingGb, 0);
});

test("a Linux APU with a BIOS carve-out still keeps the OS reserve", () => {
  // The backend reports the carve-out as the part of the row not backed by host RAM.
  const small = inferenceOn({
    available: true,
    backend: "rocm",
    devices: [
      {
        index: 0,
        name: "AMD Radeon 8060S",
        memory_total_gb: 120,
        unified_memory: true,
        shared_memory: true,
        shared_memory_host_backed_gb: 119.5,
      },
    ],
  });
  // min(120, 0.5 carve-out + 118 free - 24) = 94.5.
  assert.equal(small.unifiedLoadBudgetGb, 94.5);
  assert.equal(fitOn(small, 110), "marginal");

  const large = inferenceOn(
    {
      available: true,
      backend: "rocm",
      devices: [
        {
          index: 0,
          name: "AMD Radeon 8060S",
          memory_total_gb: 120,
          unified_memory: true,
          shared_memory: true,
          shared_memory_host_backed_gb: 56,
        },
      ],
    },
    { totalGb: 61, availableGb: 50 },
  );
  // min(120, 64 carve-out + 50 free - 24) = 90.
  assert.equal(large.unifiedLoadBudgetGb, 90);
});

test("small pools keep at least 2 GiB", () => {
  const gpu = inferenceOn(
    {
      available: true,
      backend: "vulkan",
      devices: [
        { index: 0, name: "Intel UHD", memory_total_gb: 6, shared_memory: true },
      ],
    },
    { totalGb: 8, availableGb: 7, deviceBackend: "cpu" },
  );
  // min(6 pool, 7 free - max(2, 1.2)) = 5.
  assert.equal(gpu.unifiedLoadBudgetGb, 5);
});

test("a carve-out (dedicated) APU, a discrete card and a mixed host stay null", () => {
  const carveOut = inferenceOn({
    available: true,
    backend: "rocm",
    devices: [
      {
        index: 0,
        name: "AMD Radeon 8060S",
        memory_total_gb: 96,
        unified_memory: true,
        shared_memory_host_backed_gb: 0,
      },
    ],
  });
  assert.equal(carveOut.unifiedLoadBudgetGb, null);
  assert.equal(carveOut.unifiedLoadCeilingGb, null);

  const discrete = inferenceOn(
    {
      available: true,
      backend: "cuda",
      devices: [{ index: 0, name: "RTX 4090", memory_total_gb: 24 }],
    },
    { deviceBackend: "cuda" },
  );
  assert.equal(discrete.unifiedLoadBudgetGb, null);
  assert.equal(fitOn(discrete, 23), "fits");

  const mixed = inferenceOn({
    available: true,
    backend: "vulkan",
    devices: [
      { index: 0, name: "RX 7900 XTX", memory_total_gb: 24 },
      { index: 1, name: "AMD Radeon 780M", memory_total_gb: 30, shared_memory: true },
    ],
  });
  assert.equal(mixed.unifiedLoadBudgetGb, null);
});

test("the tight-fit hint no longer names a Mac", () => {
  const en = readFileSync(
    new URL("../src/i18n/locales/en.ts", import.meta.url),
    "utf8",
  );
  const hint = en.match(/unifiedTightFitHint:\s*"([^"]*)"/)?.[1];
  assert.ok(hint);
  assert.doesNotMatch(hint, /\bMac\b/);
});
