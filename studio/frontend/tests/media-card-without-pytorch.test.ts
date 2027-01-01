// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import { classifyMediaGgufFit } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const GB = 1024 ** 3;
let snapshot: unknown = null;
const hooks = loadWithStubs<typeof GpuHooks>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  {
    react: {
      useState: (initial: unknown) => [typeof initial === "function" ? initial() : initial, () => {}],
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

const card = (index: number, name: string, gb: number, kind = "physical", shared = false) => ({
  index,
  index_kind: kind,
  name,
  memory_total_gb: gb,
  vram_free_gb: gb - 1,
  shared_memory: shared,
});

function pc(backend: string, devices: object[], { native = true, picks = true, deviceBackend = "cpu", ram = 20 } = {}) {
  const none = { available: false, backend: "cpu", devices: [] };
  snapshot = {
    status: "ready",
    device_backend: deviceBackend,
    gpu: none,
    inference_gpu: devices.length
      ? { available: true, backend, devices, gguf_gpu_ids_supported: picks }
      : none,
    native_media_gpu: native,
    memory: { total_gb: 32, available_gb: ram },
  };
}

const RTX = [card(0, "NVIDIA GeForce RTX 3060", 12), card(1, "NVIDIA GeForce RTX 4090", 24)];
const choices = () => hooks.useDiffusionGpuChoices().map((device) => device.name);

test("the pages of pictures and video read the memory of the card", () => {
  pc("cuda", [RTX[1]]);
  const gpu = hooks.useGpuInfo();
  assert.equal(gpu.available, true);
  assert.equal(gpu.memoryTotalGb, 24);
  assert.equal(gpu.backend, "cpu", "nothing of PyTorch is offered");
  // Z-Image Q8_0 on a 12 GB card with 10 GB of free RAM: called too large while only the RAM counted.
  pc("cuda", [RTX[0]], { ram: 10 });
  const small = hooks.useGpuInfo();
  assert.equal(classifyMediaGgufFit(7.2 * GB, small.memoryTotalGb, small.systemRamAvailableGb), "fits");
  assert.equal(classifyMediaGgufFit(7.2 * GB, 0, small.systemRamAvailableGb), "oom");
  pc("vulkan", [card(0, "AMD Radeon RX 7800 XT", 16, "vulkan")]);
  assert.equal(hooks.useGpuInfo().memoryTotalGb, 16);
});

test("two NVIDIA cards can be chosen, for pictures and video only", () => {
  pc("cuda", RTX);
  assert.deepEqual(choices(), RTX.map((c) => c.name));
  assert.deepEqual(hooks.useGpuDevices(true).filter(hooks.isEngineGpuDevice), []);
  pc("cuda", RTX, { picks: false });
  assert.deepEqual(choices(), []);
  pc("vulkan", [card(0, "A", 16, "vulkan"), card(1, "B", 16, "vulkan")]);
  assert.deepEqual(choices(), [], "the Vulkan engine takes no pick");
});

test("a card that these engines do not use is not shown to them", () => {
  pc("cuda", RTX, { native: false });
  assert.equal(hooks.useGpuInfo().available, false);
  assert.deepEqual(choices(), []);
  pc("cpu", []);
  assert.equal(hooks.useGpuInfo().available, false);
});

test("a chip that shares the computer's memory: the free RAM stays the budget", () => {
  const chip = card(0, "AMD Radeon(TM) Graphics", 8, "vulkan", true);
  pc("vulkan", [chip]);
  assert.equal(hooks.useGpuInfo().available, false);
  assert.equal(hooks.useGpuInfo().systemRamAvailableGb, 20);
  pc("vulkan", [chip, card(1, "AMD Radeon RX 7800 XT", 16, "vulkan")]);
  assert.equal(hooks.useGpuInfo().memoryTotalGb, 16, "only the card with its own memory counts");
  assert.equal(hooks.useGpuInfo().systemRamAvailableGb, 20);
});

test("with PyTorch its own list stays", () => {
  pc("vulkan", [card(0, "Radeon (Vulkan)", 8, "vulkan")], { deviceBackend: "rocm" });
  (snapshot as { gpu: object }).gpu = { available: true, backend: "rocm", devices: [card(0, "Radeon", 32)] };
  assert.equal(hooks.useGpuInfo().memoryTotalGb, 32);
});

test("the VRAM Budget is offered where the engine follows it", () => {
  const offered = () => hooks.useGpuDevices(true).some(hooks.takesVramBudget);
  pc("cuda", [RTX[1]]);
  assert.equal(offered(), true);
  pc("vulkan", [card(0, "AMD Radeon RX 7800 XT", 16, "vulkan")]);
  assert.equal(offered(), false);
  pc("cpu", [], { native: false });
  assert.equal(offered(), false);
  (snapshot as { gpu: object }).gpu = { available: true, backend: "rocm", devices: [card(0, "Radeon", 32)] };
  assert.equal(offered(), true);
});
