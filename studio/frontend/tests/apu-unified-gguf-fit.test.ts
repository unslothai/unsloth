// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Non-Apple shared pools: a quant that only fits by eating the OS reserve reads `marginal` (#13947).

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
    "@/lib/media-offers": { mediaAnswerOfPc: (_raw: unknown, slowRows: unknown) => ({ offers: null, slowRows }), normalizeMediaOffers: () => null },
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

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
  assert.equal(gpu.unifiedLoadBudgetGb, 94);
  assert.equal(gpu.unifiedLoadCeilingGb, 94);
  assert.equal(fitOn(gpu, 80), "fits");
  assert.equal(fitOn(gpu, 110), "marginal");
  assert.notEqual(fitOn(gpu, 130), "fits");
  assert.notEqual(fitOn(gpu, 130), "marginal");
});

test("the Vulkan iGPU row the reporter loads through gets the same reserve", () => {
  const gpu = strixHaloVulkan();
  assert.equal(gpu.unifiedLoadBudgetGb, 94.5);
  assert.equal(fitOn(gpu, 80), "fits");
  assert.equal(fitOn(gpu, 110), "marginal");
});

test("a GTT pool capped below RAM leaves the OS its room outside the pool", () => {
  // min(100.5, 0.5 + 120 free - 20.1) = 100.4, not 100.5 - 20.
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
  assert.equal(gpu.unifiedLoadBudgetGb, 0);
  assert.equal(gpu.unifiedLoadCeilingGb, 0);
  assert.equal(fitOn(gpu, 50, true), "marginal");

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
