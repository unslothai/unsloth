// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// 2x R9700 plus a 9950X iGPU (36 GiB shared RAM) neither llama.cpp nor torch can run: the Train page read
// "VRAM 100 GiB" and the chat picker offered the iGPU. Device rows are pinned, never read from the host.

import assert from "node:assert/strict";
import test from "node:test";

import { pinnableGpuContext } from "../src/hooks/gpu-selection.ts";
import { type MemoryTotalDevice } from "../src/hooks/gpu-vram.ts";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const R9700: MemoryTotalDevice = { memory_total_gb: 31.86 };
const IGPU_SHARED: MemoryTotalDevice = {
  memory_total_gb: 36.23,
  shared_memory: true,
  shared_memory_host_backed_gb: 34.26,
  unified_memory: true,
};

let snapshot: unknown = null;
const hooks = loadWithStubs<typeof GpuHooks>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  {
    react: {
      useState: (initial: unknown) => [initial, () => {}],
      useEffect: () => {},
      useMemo: (read: () => unknown) => read(),
    },
    "./use-system": {
      getCachedSystemInfo: () => snapshot,
      fetchSystemInfo: async () => null,
    },
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

function pickerIds(forDiffusion: boolean, forGguf = false): number[] | null {
  return pinnableGpuContext(hooks.useGpuDevices(forDiffusion), forDiffusion, forGguf).ids;
}

test("a GPU Studio's engines have no kernels for is never offered", () => {
  const gpu = {
    available: true,
    backend: "rocm",
    devices: [
      { index: 0, index_kind: "physical", ...R9700 },
      { index: 1, index_kind: "physical", ...R9700 },
      {
        index: 2,
        index_kind: "physical",
        ...IGPU_SHARED,
        no_llama_kernels: true,
        no_torch_kernels: true,
      },
    ],
  };
  snapshot = { status: "ready", device_backend: "rocm", gpu, inference_gpu: gpu };
  assert.deepEqual(pickerIds(false, true), [0, 1]);
  assert.deepEqual(pickerIds(true), [0, 1]);
  // A saved pick loses it instead of launching on it: an explicit pick skips the loader's arch gate.
  for (const forDiffusion of [true, false]) {
    assert.deepEqual(hooks.reconcileCachedGpuSelection([0, 2], "physical", forDiffusion, true), {
      ids: [0],
      indexKind: "physical",
    });
  }
});

test("each picker drops only the cards its own engine cannot run", () => {
  const gpu = {
    available: true,
    backend: "rocm",
    devices: [
      { index: 0, index_kind: "physical", ...R9700 },
      { index: 1, index_kind: "physical", ...R9700, no_llama_kernels: true },
      { index: 2, index_kind: "physical", ...R9700, no_torch_kernels: true },
    ],
  };
  snapshot = { status: "ready", device_backend: "rocm", gpu, inference_gpu: gpu };
  assert.deepEqual(pickerIds(false, true), [0, 2]);
  assert.deepEqual(pickerIds(true), [0, 1]);
  // Managed engines bring their own torch and are not GGUF: neither flag narrows their picks.
  assert.deepEqual(pickerIds(false), [0, 1, 2]);
  assert.deepEqual(
    hooks.useGpuDevices(true).filter(hooks.isEngineGpuDevice).map((d) => d.index),
    [0, 1, 2],
  );
  assert.deepEqual(hooks.reconcileCachedGpuSelection([1, 2], "physical"), {
    ids: [1, 2],
    indexKind: "physical",
  });
});

test("a shared-memory GPU llama.cpp can run stays offered; Automatic stays unpinned", () => {
  const gpu = {
    available: true,
    backend: "rocm",
    devices: [
      { index: 0, index_kind: "physical", ...R9700 },
      { index: 1, index_kind: "physical", ...R9700 },
      { index: 2, index_kind: "physical", ...IGPU_SHARED },
    ],
  };
  snapshot = { status: "ready", device_backend: "rocm", gpu, inference_gpu: gpu };
  assert.deepEqual(pickerIds(false, true), [0, 1, 2]);
  // The backend places discrete cards first and spills onto the iGPU only when needed.
  assert.deepEqual(hooks.reconcileCachedGpuSelection(null), { ids: null, indexKind: null });
});

test("fit capacity counts only the cards each engine can run", () => {
  const gpu = {
    available: true,
    backend: "rocm",
    devices: [
      { index: 0, index_kind: "physical", visible_ordinal: 0, ...R9700 },
      { index: 1, index_kind: "physical", visible_ordinal: 1, ...R9700 },
      {
        index: 2,
        index_kind: "physical",
        visible_ordinal: 2,
        ...IGPU_SHARED,
        no_llama_kernels: true,
        no_torch_kernels: true,
      },
    ],
  };
  snapshot = { status: "ready", device_backend: "rocm", gpu, inference_gpu: gpu };
  // Hub and recommended-model badges read these; the iGPU's 36 GiB once made it 100.
  for (const info of [hooks.useGpuInfo(), hooks.useInferenceGpuInfo()]) {
    assert.equal(info.memoryTotalGb, 63.72);
    assert.equal(info.deviceCount, 2);
    assert.equal(info.maxDeviceMemoryGb, 31.86);
    assert.equal(info.unifiedMemory, false);
  }
  // Each view drops only what its own engine cannot run.
  gpu.devices[1] = { ...gpu.devices[1], no_llama_kernels: true } as (typeof gpu.devices)[number];
  assert.equal(hooks.useInferenceGpuInfo().memoryTotalGb, 31.86);
  assert.equal(hooks.useGpuInfo().memoryTotalGb, 63.72);
});

test("an excluded shared-memory GPU's pool stays in the host RAM budget", () => {
  const gpu = {
    available: true,
    backend: "rocm",
    devices: [
      { index: 0, index_kind: "physical", visible_ordinal: 0, ...R9700 },
      { index: 1, index_kind: "physical", visible_ordinal: 1, ...IGPU_SHARED },
    ],
  };
  const memory = { available_gb: 50, total_gb: 64 };
  snapshot = { status: "ready", device_backend: "rocm", gpu, inference_gpu: gpu, memory };
  // Counted as GPU capacity, so its host-backed share leaves the RAM budget.
  assert.equal(hooks.useInferenceGpuInfo().systemRamAvailableGb, 15.74);
  gpu.devices[1] = {
    ...gpu.devices[1],
    no_llama_kernels: true,
    no_torch_kernels: true,
  } as (typeof gpu.devices)[number];
  for (const info of [hooks.useGpuInfo(), hooks.useInferenceGpuInfo()]) {
    assert.equal(info.memoryTotalGb, 31.86);
    assert.equal(info.systemRamAvailableGb, 50);
  }
});

test("training capacity keeps a shared-memory GPU torch can run", () => {
  // Training's auto-select adds it once the discrete card alone is too small, so its fit must count it.
  const gpu = {
    available: true,
    backend: "rocm",
    devices: [
      { index: 0, index_kind: "physical", visible_ordinal: 0, ...R9700 },
      { index: 1, index_kind: "physical", visible_ordinal: 1, ...IGPU_SHARED },
    ],
  };
  snapshot = { status: "ready", device_backend: "rocm", gpu, inference_gpu: gpu };
  assert.equal(hooks.useGpuInfo().memoryTotalGb, 68.09);
  gpu.devices[1] = { ...gpu.devices[1], no_torch_kernels: true } as (typeof gpu.devices)[number];
  assert.equal(hooks.useGpuInfo().memoryTotalGb, 31.86);
  // A host with only cards torch cannot run has no GPU capacity to fit against.
  gpu.devices[0] = { ...gpu.devices[0], no_torch_kernels: true } as (typeof gpu.devices)[number];
  assert.equal(hooks.useGpuInfo().memoryTotalGb, 0);
});
