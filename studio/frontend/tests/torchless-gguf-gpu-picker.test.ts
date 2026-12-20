// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import { pinnableGpuContext } from "../src/hooks/gpu-selection.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

// #22649: a --no-torch install lists no torch GPU, so the GGUF picker (and the tensor
// split sliders it gates) came from nowhere even with two NVIDIA cards llama.cpp can use.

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

const smiRows = [
  {
    index: 0,
    index_kind: "physical",
    visible_ordinal: 0,
    name: "NVIDIA GeForce RTX 5060 Ti",
    memory_total_gb: 16,
    vram_free_gb: 15,
  },
  {
    index: 1,
    index_kind: "physical",
    visible_ordinal: 1,
    name: "NVIDIA GeForce RTX 4070 Ti SUPER",
    memory_total_gb: 16,
    vram_free_gb: 14,
  },
];

function torchlessHost(pinsSupported: boolean | undefined) {
  snapshot = {
    status: "ready",
    device_backend: "cpu",
    gpu: {
      available: false,
      backend: "cpu",
      devices: [],
      gguf_gpu_ids_supported: true,
    },
    inference_gpu: {
      available: true,
      backend: "cuda",
      devices: smiRows,
      index_kind: "physical",
      gguf_gpu_ids_supported: pinsSupported,
    },
    memory: { total_gb: 64, available_gb: 48 },
  };
}

test("a torchless CUDA host offers its nvidia-smi GPUs to the GGUF picker", () => {
  torchlessHost(true);
  const devices = hooks.useGpuDevices();
  assert.deepEqual(
    devices.map((d) => [d.index, d.indexKind, d.pinnable, d.memoryFreeGb]),
    [
      [0, "physical", true, 15],
      [1, "physical", true, 14],
    ],
  );
  const context = pinnableGpuContext(devices, false, true);
  assert.deepEqual(context.ids, [0, 1]);
  assert.equal(context.indexKind, "physical");
  assert.deepEqual(hooks.cachedPinnableGpuIndices(), [0, 1]);
});

test("the torchless rows are never offered to torch-run engines", () => {
  torchlessHost(true);
  assert.deepEqual(
    hooks.useGpuDevices(true).filter(hooks.isEngineGpuDevice),
    [],
  );
});

test("rows the backend does not mark pinnable stay hidden from the picker", () => {
  // Beside a ROCm / XPU torch, nvidia-smi rows are not the ids a pick is checked against.
  for (const flag of [false, undefined]) {
    torchlessHost(flag);
    assert.deepEqual(hooks.useGpuDevices(), []);
    assert.deepEqual(hooks.cachedPinnableGpuIndices(), []);
  }
});

test("a Vulkan-only card never shares an id with a torchless CUDA card", () => {
  // A CUDA + Vulkan llama.cpp: the extra row's index is a Vulkan ordinal, here equal to a CUDA id.
  torchlessHost(true);
  const state = snapshot as { inference_gpu: Record<string, unknown> };
  state.inference_gpu = {
    ...state.inference_gpu,
    backend: "cuda+vulkan",
    index_kind: "mixed",
    devices: [
      ...smiRows,
      {
        index: 1,
        index_kind: "vulkan",
        visible_ordinal: 1,
        name: "AMD Radeon RX 7900 XTX",
        memory_total_gb: 24,
        vram_free_gb: 23,
      },
    ],
  };
  // The memory fit of a model pinned to card 1 sums every row with that index.
  assert.deepEqual(
    hooks.useGpuDevices().map((d) => [d.index, d.name]),
    [
      [0, "NVIDIA GeForce RTX 5060 Ti"],
      [1, "NVIDIA GeForce RTX 4070 Ti SUPER"],
    ],
  );
});

test("a torch GPU inventory still wins over the inference rows", () => {
  torchlessHost(true);
  const state = snapshot as { gpu: Record<string, unknown> };
  state.gpu = {
    available: true,
    backend: "cuda",
    devices: [{ index: 3, index_kind: "physical", name: "NVIDIA H100" }],
  };
  assert.deepEqual(
    hooks.useGpuDevices().map((d) => d.index),
    [3],
  );
});
