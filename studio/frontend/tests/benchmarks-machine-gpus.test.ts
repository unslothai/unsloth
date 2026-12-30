// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { machineGpus } from "../src/features/benchmarks/lib/machine-gpus.ts";
import type { GpuDevice, SystemGpuInfo } from "../src/hooks/use-system.ts";

const gpu = (backend: string, devices: Partial<GpuDevice>[]) =>
  ({ available: true, backend, devices }) as SystemGpuInfo;
const read = (info: SystemGpuInfo | null) => {
  const { cards, totalGb, usedGb, shared } = machineGpus(info);
  return { names: cards.map((d) => d.name), totalGb, usedGb, shared };
};

// 2x Radeon AI PRO R9700 beside a Ryzen 9 9950X on Windows ROCm.
const r9700 = { name: "AMD Radeon AI PRO R9700", memory_total_gb: 31.86, vram_used_gb: 6, shared_memory: false };
const builtIn = {
  name: "AMD Radeon(TM) Graphics",
  memory_total_gb: 36.23,
  shared_memory: true,
  unified_memory: true,
  shared_memory_host_backed_gb: 34.26,
};

test("a built-in GPU beside graphics cards counts for neither the name nor the memory", () => {
  const cards = { names: [r9700.name, r9700.name], totalGb: 63.72, usedGb: 12, shared: false };
  for (const vram_used_gb of [1.5, undefined])
    assert.deepEqual(read(gpu("rocm", [r9700, r9700, { ...builtIn, vram_used_gb }])), cards);
  const vulkan = [r9700, r9700, { ...builtIn, vram_used_gb: 1.5 }].map((d) => ({ ...d, index_kind: "vulkan" }));
  assert.deepEqual(read(gpu("vulkan", vulkan)), cards);
});

test("a built-in GPU on its own is the machine's GPU", () => {
  const alone = { ...builtIn, vram_used_gb: 1.5 };
  assert.deepEqual(read(gpu("rocm", [alone])), {
    names: [builtIn.name],
    totalGb: 36.23,
    usedGb: 1.5,
    shared: false,
  });
  assert.deepEqual(read(gpu("vulkan", [{ ...alone, index_kind: "vulkan" }])), {
    names: [builtIn.name],
    totalGb: 36.23,
    usedGb: null,
    shared: true,
  });
  assert.deepEqual(read(null), { names: [], totalGb: 0, usedGb: null, shared: false });
});
