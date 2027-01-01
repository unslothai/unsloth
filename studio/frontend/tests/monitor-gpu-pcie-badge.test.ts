// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  monitorGpuHeader,
  monitorGpus,
  pcieLinkBadge,
} from "../src/components/monitor-cards.ts";
import type { GpuDevice } from "../src/hooks/use-system.ts";
import { readSrc } from "./helpers/kit.ts";

const cudaCard = {
  index: 0,
  index_kind: "physical",
  name: "NVIDIA GeForce RTX 3050",
  memory_total_gb: 8,
  vram_used_gb: 1.2,
  pcie_link_gen: 4,
  pcie_link_width: 4,
} as GpuDevice;

const vulkanRadeon = {
  index: 0,
  index_kind: "vulkan",
  name: "AMD Radeon RX 7900 XTX (RADV NAVI31)",
  memory_total_gb: 24,
  vram_used_gb: 18.2,
  is_displayed_gpu: false,
  pcie_link_gen: 4,
  pcie_link_width: 16,
} as GpuDevice;

test("monitorGpuHeader prefers PCIe link badge over GGUF on Vulkan/ggufOnly cards", () => {
  const gpus = monitorGpus({
    gpu: { available: true, backend: "cuda", devices: [cudaCard] },
    inference_gpu: {
      available: true,
      backend: "vulkan",
      devices: [vulkanRadeon, { ...cudaCard, index: 1, index_kind: "vulkan", is_displayed_gpu: true }],
    },
  });
  assert.equal(gpus.length, 2);

  const primaryHeader = monitorGpuHeader(gpus[0]);
  assert.equal(primaryHeader.badge, "PCIe 4.0 x4");
  assert.equal(primaryHeader.titleHint, "NVIDIA GeForce RTX 3050 · PCIe 4.0 x4");

  const vulkanHeader = monitorGpuHeader(gpus[1]);
  assert.equal(vulkanHeader.badge, "PCIe 4.0 x16");
  assert.equal(
    vulkanHeader.titleHint,
    "AMD Radeon RX 7900 XTX (RADV NAVI31) · PCIe 4.0 x16 · Vulkan",
  );
});

test("monitorGpuHeader falls back to GGUF badge when PCIe link telemetry is unavailable", () => {
  const withoutPcie = {
    ...vulkanRadeon,
    pcie_link_gen: undefined,
    pcie_link_width: undefined,
  } as GpuDevice;
  assert.equal(pcieLinkBadge(withoutPcie), null);
  const header = monitorGpuHeader({
    device: withoutPcie,
    label: null,
    ggufOnly: true,
  });
  assert.equal(header.badge, "GGUF");
  assert.equal(header.titleHint, "AMD Radeon RX 7900 XTX (RADV NAVI31) · Vulkan");

  const multiCardHeader = monitorGpuHeader({
    device: cudaCard,
    label: "GPU 0",
    ggufOnly: false,
  });
  assert.equal(multiCardHeader.badge, "GPU 0");
  assert.equal(multiCardHeader.titleHint, "NVIDIA GeForce RTX 3050 · PCIe 4.0 x4");
});

test("Monitor GpuCard renders monitorGpuHeader without truncating caption with GGUF models only", () => {
  const monitorPage = readSrc("features/monitor/monitor-page.tsx");
  assert.match(monitorPage, /monitorGpuHeader\(gpu\)/);
  assert.doesNotMatch(monitorPage, /GGUF models only/);
});
