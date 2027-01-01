// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Settings > System left out a card that only llama.cpp can use, such as a Radeon beside an NVIDIA card (#29449).

import assert from "node:assert/strict";
import test from "node:test";
import * as cards from "../src/components/monitor-cards.ts";
import * as details from "../src/components/monitor-details.ts";
import * as share from "../src/components/monitor-share.ts";
import { onboardingAccelerator } from "../src/features/onboarding/lib/accelerator.ts";
import * as memoryDisplay from "../src/hooks/gpu-memory-display.ts";
import * as vram from "../src/hooks/gpu-vram.ts";
import type { GpuDevice, SystemGpuInfo } from "../src/hooks/use-system.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const rtx3050: GpuDevice = {
  index: 0, index_kind: "physical", visible_ordinal: 0, name: "NVIDIA GeForce RTX 3050",
  memory_total_gb: 8, vram_used_gb: 7.1, vram_free_gb: 0.9, gpu_utilization_pct: 31, temperature_c: 51,
};
const vulkan3050 = { ...rtx3050, index: 1, index_kind: "vulkan", visible_ordinal: 1, is_displayed_gpu: true } as GpuDevice;
const radeon = {
  index: 0, index_kind: "vulkan", visible_ordinal: 0, name: "AMD Radeon RX 7900 XTX (RADV NAVI31)",
  memory_total_gb: 24, vram_used_gb: 22.7, vram_free_gb: 1.3, gpu_utilization_pct: 88, temperature_c: 64,
  shared_memory: false, is_displayed_gpu: false,
} as GpuDevice;
const igpu = {
  index: 1, index_kind: "vulkan", visible_ordinal: 1, name: "AMD Radeon Graphics (RADV RAPHAEL)",
  memory_total_gb: 20, vram_free_gb: 20, shared_memory: true, is_displayed_gpu: false,
} as GpuDevice;
const info = (backend: string, devices: GpuDevice[]): SystemGpuInfo =>
  ({ available: devices.length > 0, backend, devices, vram_used_gb_aggregate: null }) as SystemGpuInfo;
type Pc = { gpu: SystemGpuInfo; inference_gpu: SystemGpuInfo };
const pc = (gpu: SystemGpuInfo, inference_gpu = gpu): Pc => ({ gpu, inference_gpu });
const mixed = pc(info("cuda", [rtx3050]), info("vulkan", [radeon, vulkan3050]));

const MODEL = {
  id: "chat:gguf", kind: "text", source: "chat", name: "a/Chat-GGUF", detail: "GGUF",
  residentMib: 28 * 1024, residentOnGpu: true,
  residentVulkanMib: { "0": 22 * 1024, "1": 6 * 1024 },
};

const names = new Proxy({}, { get: (_, name) => (name === "then" ? undefined : name), has: () => true });
const text = (node: unknown): string =>
  Array.isArray(node) ? node.map(text).join("")
    : typeof node === "string" ? node
      : text((node as { props?: { children?: unknown } } | null)?.props?.children ?? "");

async function settingsSystem(system: Pc, entries: object[] = []) {
  const overlay = { showUnslothShare: true, showModelBreakdown: false, detailMetrics: [], refreshMs: 2000 };
  const stubs: Record<string, unknown> = {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@/components/monitor-cards": cards,
    "@/components/monitor-details": details,
    "@/components/monitor-share": share,
    "@/hooks/gpu-memory-display": memoryDisplay,
    "@/hooks/gpu-vram": vram,
    "@/components/monitor-refresh": { MONITOR_REFRESH_OPTIONS_MS: [], monitorRefreshMs: () => 2000 },
    "@/hooks/use-system": {
      aggregateGpuMemoryTotalGb: vram.aggregateGpuMemoryTotalGb,
      useSystemInfo: () => ({
        status: "ready", device_backend: system.gpu.backend, ml_packages: {}, ...system,
        memory: { total_gb: 64, available_gb: 40, percent_used: 37 },
      }),
    },
    "@/features/loaded-models/use-loaded-models": { useLoadedModels: () => ({ polledEntries: entries }) },
    "@/features/npu": { useNpuStatus: () => [null] },
    "@/features/auth": { useIsAccountOwner: () => true },
    "@/i18n": { useT: () => (key: string, values?: object) => [key.split(".").pop(), ...Object.values(values ?? {})].join(" ") },
    "@/lib/api-base": { isTauri: false },
    "@/lib/temperature-unit": { useTemperatureUnit: () => "C" },
    "@/lib/utils": { cn: () => "" },
    "@tanstack/react-router": { useNavigate: () => () => undefined },
    "../api/hugging-face-cache": { loadHuggingFaceCacheSettings: async () => null },
    "../components/cache-storage-rows": { useCacheStorage: () => ({ entries: [] }), CacheStorageRows: "CacheStorageRows" },
    "../components/storage-overview": { STORAGE_COLORS: {}, StorageBar: "StorageBar" },
    "../stores/monitor-overlay-store": { useMonitorOverlayStore: () => overlay },
    "../stores/settings-dialog-store": { useSettingsDialogStore: (pick: (state: object) => unknown) => pick({}) },
    "../stores/settings-panel-prefs-store": { useSettingsPanelPrefsStore: (pick: (state: object) => unknown) => pick({}) },
  };
  const { ResourcesTab } = loadWithStubs<{ ResourcesTab: () => unknown }>(
    new URL("../src/features/settings/tabs/resources-tab.tsx", import.meta.url),
    new Proxy(stubs, { get: (known, name) => Reflect.get(known, name) ?? names, has: () => true }),
  );
  const view = open(ResourcesTab);
  await view.settle();
  const tile = view.find("div").map((div) => text(div)).find((line) => /^(vram|memory)/.test(line));
  const rows = view.find("div").filter((div) => /-(NVIDIA|AMD|Apple)/.test(div.key ?? "") && div.key !== undefined);
  assert.equal(new Set(rows.map((row) => row.key)).size, rows.length, "two cards share a React key");
  const bar = view.find("MemoryShareBar").at(-1);
  return {
    tile,
    cards: rows.map((row) => text(row)),
    models: (bar?.props.segments as { kind: string; gb: number }[] | undefined)?.find((s) => s.kind === "unsloth")?.gb ?? null,
  };
}

test("a card only llama.cpp can use counts in the VRAM tile and gets its own row", async () => {
  const shown = await settingsSystem(mixed, [MODEL]);
  assert.match(shown.tile ?? "", /^vram93%29\.8 GiB \/ 32 GiB/);
  assert.equal(shown.cards.length, 2);
  // Both are card 0 of their backend: each keeps its own name and readings.
  assert.match(shown.cards[0], /RTX 3050.*deviceWithIndex 0, CUDA.*7\.1 GiB 8 GiB.*31%.*51°C/);
  assert.match(shown.cards[1], /RX 7900 XTX.*deviceWithIndex 0, VULKAN.*22\.7 GiB 24 GiB.*88%.*64°C/);
  assert.equal(shown.models, 28);
});

test("a CUDA and Vulkan llama.cpp build, and NVIDIA beside ROCm PyTorch, show both cards too", async () => {
  const build = await settingsSystem(pc(info("cuda", [rtx3050]), info("cuda+vulkan", [rtx3050, radeon])), [MODEL]);
  assert.match(build.tile ?? "", /29\.8 GiB \/ 32 GiB/);
  assert.match(build.cards[1], /RX 7900 XTX.*0, VULKAN/);
  const trained = { ...radeon, index_kind: "physical", name: "AMD Radeon RX 7900 XTX", is_displayed_gpu: undefined };
  const rocm = await settingsSystem(pc(info("rocm", [trained]), info("cuda", [rtx3050])), [MODEL]);
  assert.match(rocm.tile ?? "", /29\.8 GiB \/ 32 GiB/);
  assert.match(rocm.cards[1], /RTX 3050.*0, CUDA/);
  assert.deepEqual([build.models, rocm.models], [28, 28]);
});

test("a usage known only for the whole PC is added up, and an unread card leaves it unknown", () => {
  const blind = { ...info("cuda", [{ ...rtx3050, vram_used_gb: undefined }]), vram_used_gb_aggregate: 7 };
  const total = (extra: GpuDevice) =>
    cards.allCardsGpu(pc(blind, info("vulkan", [extra])))?.vram_used_gb_aggregate;
  assert.deepEqual([total({ ...radeon, vram_used_gb: 3 }), total({ ...radeon, vram_used_gb: undefined })], [10, null]);
});

// These read the same before the change.
test("PCs without such a card keep their rows and total", async () => {
  const second = { ...rtx3050, index: 1, visible_ordinal: 1, vram_used_gb: 2, vram_free_gb: 6 } as GpuDevice;
  const shared = (name: string, extra: object): GpuDevice =>
    ({ index: 0, index_kind: "relative", visible_ordinal: 0, name, shared_memory: true, ...extra }) as GpuDevice;
  const mac = shared("Apple Silicon (Apple M5 Max)", {
    unified_memory: true, memory_total_gb: 64, shared_memory_host_backed_gb: 64, vram_used_gb: 20, vram_free_gb: 40,
  });
  const rocmCard = { ...radeon, index_kind: "physical", name: "AMD Radeon RX 7900 XTX" } as GpuDevice;
  const own = { ...vulkan3050, index: 0, visible_ordinal: 0 } as GpuDevice;
  for (const [name, system, count, tile] of [
    ["one NVIDIA card", pc(info("cuda", [rtx3050])), 1, /^vram89%7\.1 GiB \/ 8 GiB/],
    ["one NVIDIA card, Vulkan llama.cpp", pc(info("cuda", [rtx3050]), info("vulkan", [own])), 1, /^vram89%7\.1 GiB \/ 8 GiB/],
    ["one AMD card", pc(info("rocm", [rocmCard])), 1, /^vram95%22\.7 GiB \/ 24 GiB/],
    ["a chip that borrows RAM", pc(info("cuda", [rtx3050]), info("vulkan", [own, igpu])), 1, /^vram89%7\.1 GiB \/ 8 GiB/],
    ["two equal cards", pc(info("cuda", [rtx3050, second])), 2, /^vram57%9\.1 GiB \/ 16 GiB/],
    ["two equal cards, Vulkan llama.cpp", pc(info("cuda", [rtx3050, second]), info("vulkan", [own, { ...own, index: 1 }])), 2, /^vram57%9\.1 GiB \/ 16 GiB/],
    ["Mac", pc(info("mlx", [mac])), 1, /^memory31%20 GiB \/ 64 GiB/],
    ["no card", pc(info("cpu", [])), 0, /^vram.*noGpu/],
  ] as const) {
    const shown = await settingsSystem(system);
    assert.match(shown.tile ?? "", tile, name);
    assert.equal(shown.cards.length, count, name);
  }
});

test("the start screen counts the extra card", () => {
  const inference = { available: true, name: "RX 7900 XTX", dedicatedMemoryTotalGb: 32, deviceCount: 2, unifiedMemory: false };
  const torch = { gpuName: "RTX 3050", vramTotalGb: 8, gpus: [{ name: "RTX 3050", vramTotalGb: 8 }] };
  const count = (ggufOnlyCount: number) => onboardingAccelerator(torch, { ...inference, ggufOnlyCount }, false).gpuCount;
  assert.deepEqual([count(0), count(1)], [1, 2]);
});
