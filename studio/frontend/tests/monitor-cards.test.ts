// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";

import {
  holdsModelsInVram,
  monitorGpus,
  npuActive,
  npuCard,
  shortCardName,
  unusableGpuNames,
  vramCards,
} from "../src/components/monitor-cards.ts";
import type { LoadedModelEntry } from "../src/features/loaded-models/loaded-models-sources.ts";
import type { NpuStatus } from "../src/features/npu/api.ts";
import type { GpuDevice } from "../src/hooks/use-system.ts";
import { readSrc } from "./helpers/kit.ts";

// As /api/system reports on Windows ROCm; the iGPU has no usage reading.
const r9700 = (index: number, used: number): GpuDevice =>
  ({ index, index_kind: "physical", name: "AMD Radeon AI PRO R9700", memory_total_gb: 31.86,
     shared_memory: false, unified_memory: false, vram_used_gb: used, vram_free_gb: 31.86 - used }) as GpuDevice;
const igpu = { index: 2, index_kind: "physical", name: "AMD Radeon(TM) Graphics", memory_total_gb: 36.23,
  shared_memory: true, unified_memory: true, shared_memory_host_backed_gb: 34.26 } as GpuDevice;

test("an iGPU beside dedicated cards neither blanks nor pads the VRAM total", () => {
  const devices = [r9700(0, 6.62), r9700(1, 7.73), igpu];
  const vram = vramCards(devices, { devices });
  assert.equal(vram.cards.length, 2);
  assert.equal(vram.totalGb, 63.72);
  assert.ok(Math.abs((vram.usedGb ?? 0) - 14.35) < 1e-9);
  assert.deepEqual(vram.rows.map((row) => [row.label, row.name, row.usedGb, row.totalGb]), [
    ["GPU 0", "AI PRO R9700", 6.62, 31.86],
    ["GPU 1", "AI PRO R9700", 7.73, 31.86],
  ]);
});

test("one card gets no per-card rows, and a card without a reading stays unknown", () => {
  const one = [r9700(0, 4)];
  assert.deepEqual(vramCards(one, { devices: one }).rows, []);
  const blind = [{ ...r9700(0, 0), vram_used_gb: undefined }, r9700(1, 2)] as GpuDevice[];
  const vram = vramCards(blind, { devices: blind });
  assert.equal(vram.usedGb, null);
  assert.equal(vram.rows[0].usedGb, null);
});

test("shared-only hosts keep their devices: there is nothing dedicated to prefer", () => {
  assert.equal(vramCards([igpu], { devices: [igpu] }).cards.length, 1);
});

test("the floating monitor and Settings both read VRAM through vramCards", () => {
  assert.match(readSrc("components/floating-monitor.tsx"), /vramCards\(devices, memoryDisplay\.usageGpu\)/);
  assert.match(readSrc("features/settings/tabs/resources-tab.tsx"), /vramCards\(memoryDisplay\.usageDevices, memoryDisplay\.usageGpu\)/);
  const monitor = readSrc("components/floating-monitor.tsx");
  assert.match(monitor, /vram\.rows\.map\(\(row, position\) => \{[\s\S]*?<MeterRow[\s\S]*?testId="floating-monitor-gpu-card"/);
  assert.doesNotMatch(monitor, /CardRows/);
});

test("card names drop the vendor prefix every row would repeat", () => {
  assert.equal(shortCardName("NVIDIA GeForce RTX 4090"), "RTX 4090");
  assert.equal(shortCardName("NVIDIA A100-SXM4-80GB"), "A100-SXM4-80GB");
  assert.equal(shortCardName("Intel(R) Arc(TM) A770 Graphics"), "A770 Graphics");
  assert.equal(shortCardName("Apple M5"), "Apple M5");
  assert.equal(shortCardName(undefined), "GPU");
});

test("an aggregate the cards cannot split keeps its own row (Windows ROCm, #7452)", () => {
  const blind = [r9700(0, 0), r9700(1, 0)].map((card) => ({ ...card, vram_used_gb: undefined })) as GpuDevice[];
  const vram = vramCards(blind, { devices: blind, vram_used_gb_aggregate: 9.5 });
  assert.equal(vram.usedGb, 9.5);
  assert.deepEqual(vram.rows.map((row) => row.usedGb), [null, null]);
  assert.equal(vram.showTotal, true);
  const read = [r9700(0, 4), r9700(1, 2)];
  assert.equal(vramCards(read, { devices: read }).showTotal, false);
  assert.equal(vramCards([r9700(0, 4)], { devices: [r9700(0, 4)] }).showTotal, true);
  assert.match(readSrc("components/floating-monitor.tsx"), /discreteVram && \(vram\.showTotal \|\| vramSegments\)/);
});

test("an APU's carve-out keeps its models in the RAM split, in the monitor and in Settings alike", () => {
  // Strix Halo on Windows ROCm: a reserved carve-out is dedicated memory but still host RAM.
  const apu = { ...igpu, memory_total_gb: 96, shared_memory: true } as GpuDevice;
  assert.equal(holdsModelsInVram(vramCards([apu], { devices: [apu] }).cards), false);
  assert.equal(holdsModelsInVram(vramCards([r9700(0, 6.62), igpu], undefined).cards), true);
  for (const file of ["components/floating-monitor.tsx", "features/settings/tabs/resources-tab.tsx"]) {
    assert.match(readSrc(file), /holdsModelsInVram\(vram\.cards\)/, file);
  }
});

test("card rows use the visible ordinal the detail rows use", () => {
  const masked = [{ ...r9700(2, 1), visible_ordinal: 0 }, { ...r9700(3, 2), visible_ordinal: 1 }] as GpuDevice[];
  assert.deepEqual(vramCards(masked, { devices: masked }).rows.map((row) => row.label), ["GPU 0", "GPU 1"]);
});

const hx370 = {
  supported: true,
  ready: true,
  hardware: { present: true, supported: true, family: "XDNA2", name: "AMD Ryzen AI 9 HX 370 NPU",
    driver: "installed", driver_version: "32.0.203.280" },
} as NpuStatus;
const npuRow = (extra: Partial<LoadedModelEntry> = {}): LoadedModelEntry => ({
  id: "chat:qwen3.5-9b-FLM", kind: "text", source: "chat", name: "qwen3.5-9b-FLM", detail: "NPU",
  residentMib: 6656, residentOnGpu: false, ...extra,
});

test("no supported NPU, no card: this PC's absent XDNA 1 entry included", () => {
  assert.equal(npuCard(null, [npuRow()], 10), null);
  const ghost = { supported: false, hardware: { present: true, supported: false, family: "XDNA1",
    name: "NPU Compute Accelerator Device", driver: "installed", driver_version: "32.0.20102.3930" } } as NpuStatus;
  assert.equal(npuCard(ghost, [npuRow()], 10), null);
});

test("a supported NPU without FastFlowLM installed shows no card", () => {
  assert.equal(npuCard({ ...hx370, ready: false }, [npuRow()], 10), null);
  assert.equal(npuActive({ ...hx370, ready: false }), false);
  assert.equal(npuActive(hx370), true);
  assert.equal(npuActive(null), false);
});

test("the NPU card names the device, its driver, and the model resident in system RAM", () => {
  assert.deepEqual(npuCard(hx370, [npuRow({ detail: "NPU · Vision" })], 12.4), {
    name: "AMD Ryzen AI 9 HX 370 NPU",
    driver: "32.0.203.280",
    model: "qwen3.5-9b-FLM",
    residentGb: 6.5,
    loadPercent: 12.4,
  });
});

test("the NPU card only takes the NPU's own row, and a missing load stays unknown", () => {
  const gguf = npuRow({ id: "chat:gemma", name: "unsloth/gemma-3-4b-it-GGUF", detail: "GGUF · Q4_K_M" });
  const card = npuCard(hx370, [gguf, npuRow({ detail: "Loading", loading: true })], null);
  assert.equal(card?.model, null);
  assert.equal(card?.residentGb, null);
  assert.equal(card?.loadPercent, null);
  assert.equal(npuCard(hx370, [], Number.NaN)?.loadPercent, null);
  // Unsized means an older /status.
  assert.equal(npuCard(hx370, [npuRow({ residentMib: undefined })], 0)?.residentGb, null);
  assert.equal(npuCard(hx370, [], 0)?.loadPercent, 0);
});

test("Linux names the amdxdna driver module with its version", () => {
  const linux = { ...hx370, hardware: { ...hx370.hardware, driver: "amdxdna", driver_version: null } } as NpuStatus;
  assert.equal(npuCard(linux, [], null)?.driver, "amdxdna");
});

test("Settings and the floating monitor both build the NPU card through npuCard", () => {
  for (const file of ["components/floating-monitor.tsx", "features/settings/tabs/resources-tab.tsx"]) {
    const source = readSrc(file);
    assert.match(source, /npuCard\(/, file);
    assert.match(source, /settings\.resources\.liveMonitor\.npu"/, file);
  }
  assert.match(readSrc("components/floating-monitor.tsx"), /testId="floating-monitor-npu"/);
  assert.match(readSrc("hooks/use-system.ts"), /npu_load_percent\?: number \| null/);
});

test("every locale labels the NPU card", () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  const locales = readdirSync(dir).filter((name) => name.endsWith(".ts"));
  assert.equal(locales.length, 25);
  for (const name of locales) {
    const source = readFileSync(new URL(name, dir), "utf8");
    for (const key of ["npu", "npuDriver", "npuModelInRam", "swap"]) {
      assert.match(source, new RegExp(String.raw`\n\s+${key}: "`), `${name} lacks liveMonitor.${key}`);
    }
  }
});

const gpuInfo = (backend: string, devices: GpuDevice[], extra = {}) => ({
  available: devices.length > 0,
  backend,
  devices,
  ...extra,
});
const rtx = { index: 0, index_kind: "physical", name: "NVIDIA GeForce RTX 4090", memory_total_gb: 24, vram_used_gb: 1.2 } as GpuDevice;
const radeon = { index: 1, index_kind: "vulkan", name: "AMD Radeon RX 7900 XTX (RADV NAVI31)", memory_total_gb: 24, vram_used_gb: 22.6 } as GpuDevice;

test("a card only llama.cpp can use gets its own entry, once", () => {
  const gpus = monitorGpus({
    gpu: gpuInfo("cuda", [rtx]),
    inference_gpu: gpuInfo("cuda+vulkan", [rtx, radeon]),
  });
  assert.deepEqual(
    gpus.map(({ key, name, ggufOnly, vramTotalGb }) => ({ key, name, ggufOnly, vramTotalGb })),
    [
      { key: "0", name: "RTX 4090", ggufOnly: false, vramTotalGb: 24 },
      { key: "gguf-1", name: "RX 7900 XTX", ggufOnly: true, vramTotalGb: 24 },
    ],
  );
  const vulkan = (displayed: boolean | null) =>
    monitorGpus({
      gpu: gpuInfo("cuda", [rtx]),
      inference_gpu: gpuInfo("vulkan", [{ ...radeon, is_displayed_gpu: displayed }]),
    }).length;
  assert.deepEqual([vulkan(true), vulkan(null), vulkan(false)], [1, 1, 2]);
});

test("beside ROCm training the CUDA card is the extra one, and the Radeon shows once", () => {
  const trained = { ...radeon, index: 0, index_kind: "physical", name: "AMD Radeon RX 7900 XTX" } as GpuDevice;
  const gpus = monitorGpus({
    gpu: gpuInfo("rocm", [trained]),
    inference_gpu: gpuInfo("cuda+vulkan", [rtx, radeon]),
  });
  assert.deepEqual(gpus.map(({ name, ggufOnly }) => [name, ggufOnly]), [
    ["RX 7900 XTX", false],
    ["RTX 4090", true],
  ]);
});

test("memory an iGPU borrows from the system is never called VRAM", () => {
  const vram = (total: number, borrowed: number) =>
    monitorGpus({
      gpu: gpuInfo("rocm", [
        { ...igpu, memory_total_gb: total, shared_memory_host_backed_gb: borrowed },
      ]),
    })[0].vramTotalGb;
  assert.deepEqual([vram(36.23, 36.23), vram(36.23, 34.26), vram(112, 16)], [null, null, 96]);
  const gpus = monitorGpus({ gpu: gpuInfo("rocm", [r9700(0, 14.6), igpu]) });
  assert.deepEqual(
    gpus.map((gpu) => [gpu.label, gpu.vramTotalGb]),
    [
      ["GPU 0", 31.86],
      ["GPU 2", null],
    ],
  );
});

test("a card PyTorch cannot use is named, not reported as missing", () => {
  const mismatch = { reason: "torch_cpu_build" };
  const gpu = gpuInfo("cpu", [], { mismatch, physical_devices: [{ name: "NVIDIA GeForce RTX 4090" }] });
  assert.deepEqual(unusableGpuNames({ gpu }), ["NVIDIA GeForce RTX 4090"]);
  assert.deepEqual(unusableGpuNames({ gpu, inference_gpu: gpuInfo("vulkan", [radeon]) }), []);
  assert.deepEqual(unusableGpuNames({ gpu: gpuInfo("cpu", []) }), []);
});
