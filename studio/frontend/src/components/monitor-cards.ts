// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  carveOutVramGb,
  gpuMemoryTotalsGb,
  resolveGpuVramUsedGb,
  sharesHostMemoryDevice,
  type VramReportingGpu,
} from "../hooks/gpu-vram.ts";
import type {
  GpuDevice,
  SystemGpuInfo,
  SystemInfoResponse,
} from "../hooks/use-system.ts";
import type { LoadedModelEntry } from "../features/loaded-models/loaded-models-sources.ts";
import type { NpuStatus } from "../features/npu/api.ts";

export interface CardUsage {
  key: string;
  label: string;
  name: string;
  title: string;
  usedGb: number | null;
  totalGb: number;
}

const VENDOR_PREFIX = /^(?:AMD\s+Radeon(?:\(TM\))?|NVIDIA(?:\s+GeForce)?|Intel(?:\(R\))?\s+Arc(?:\(TM\))?)\s+/i;
const MESA_SUFFIX = /\s+\((?:RADV|NVK|AMD open-source driver)\b[^)]*\)$/i;
const APPLE_NAME = /^Apple Silicon \((Apple M[^)]*)\)$/;

export function shortCardName(name: string | undefined): string {
  if (!name) return "GPU";
  return (
    name.replace(APPLE_NAME, "$1").replace(MESA_SUFFIX, "").replace(VENDOR_PREFIX, "") || name
  );
}

export interface VramCards {
  cards: GpuDevice[];
  totalGb: number;
  /** null = unknown, not 0. */
  usedGb: number | null;
  rows: CardUsage[];
  showTotal: boolean;
}

// A carve-out APU's shared part is in the RAM row.
function vramTotalGb(cards: GpuDevice[]): number {
  return (
    carveOutVramGb(cards, null, null)?.totalGb ??
    gpuMemoryTotalsGb(cards).total
  );
}

/** An iGPU's missing reading would blank the total. */
export function vramCards(
  devices: GpuDevice[],
  usageGpu: VramReportingGpu | null | undefined,
): VramCards {
  const dedicated = devices.filter((device) => !sharesHostMemoryDevice(device));
  const cards = dedicated.length > 0 ? dedicated : devices;
  const usedGb =
    cards.length === devices.length
      ? resolveGpuVramUsedGb(usageGpu)
      : resolveGpuVramUsedGb({ devices: cards });
  const rows =
    cards.length > 1
      ? cards.map((card, position) => ({
          key: `${card.index ?? position}`,
          // Ordinal as in detail rows and Settings.
          label: `GPU ${card.visible_ordinal ?? card.index ?? position}`,
          name: shortCardName(card.name),
          title: card.name ?? "GPU",
          usedGb: Number.isFinite(card.vram_used_gb) ? (card.vram_used_gb as number) : null,
          totalGb: vramTotalGb([card]),
        }))
      : [];
  const showTotal =
    rows.length === 0 || (usedGb !== null && rows.some((row) => row.usedGb === null));
  return { cards, totalGb: vramTotalGb(cards), usedGb, rows, showTotal };
}

type GpuInventories = Pick<SystemInfoResponse, "gpu" | "inference_gpu">;

export function displayedGpu(
  system: GpuInventories | null | undefined,
): SystemGpuInfo | null {
  if (!system) return null;
  return system.gpu?.available
    ? system.gpu
    : (system.inference_gpu ?? system.gpu ?? null);
}

export function ggufOnlyCards(system: GpuInventories | null | undefined): GpuDevice[] {
  const { gpu, inference_gpu: inference } = system ?? {};
  if (!(gpu?.available && inference?.available) || inference.backend === gpu.backend) {
    return [];
  }
  const backends = inference.backend?.split("+") ?? [];
  if (backends.length > 1) {
    if (backends.includes(gpu.backend ?? "")) {
      return inference.devices.filter((device) => device.index_kind === "vulkan");
    }
    // ROCm or XPU training: Vulkan repeats the training card.
    const shown = gpu.devices.map((device) => shortCardName(device.name));
    return inference.devices.filter((device) => {
      const at = device.index_kind === "vulkan" ? shown.indexOf(shortCardName(device.name)) : -1;
      if (at >= 0) shown.splice(at, 1);
      return at < 0;
    });
  }
  if (backends[0] === "vulkan") {
    return inference.devices.filter(
      (device) => device.is_displayed_gpu === false && !sharesHostMemoryDevice(device),
    );
  }
  return inference.devices;
}

export function extraVramCards(system: GpuInventories | null | undefined): GpuDevice[] {
  return ggufOnlyCards(system).filter((device) => !sharesHostMemoryDevice(device));
}

export function allCardsGpu(system: GpuInventories | null | undefined): SystemGpuInfo | null {
  const shown = displayedGpu(system);
  const extra = extraVramCards(system);
  if (!shown || extra.length === 0) return shown;
  const aggregate = shown.vram_used_gb_aggregate;
  const extraUsedGb = resolveGpuVramUsedGb({ devices: extra });
  return {
    ...shown,
    devices: [...shown.devices, ...extra],
    vram_used_gb_aggregate:
      Number.isFinite(aggregate) && extraUsedGb !== null
        ? (aggregate as number) + extraUsedGb
        : null,
  };
}

export interface MonitorGpu {
  key: string;
  device: GpuDevice;
  name: string;
  label: string | null;
  ggufOnly: boolean;
  /** Null: no memory of its own. */
  vramTotalGb: number | null;
}

export function pcieLinkBadge(
  device: Pick<GpuDevice, "pcie_link_gen" | "pcie_link_width">,
): string | null {
  return device.pcie_link_gen && device.pcie_link_width
    ? `PCIe ${device.pcie_link_gen}.0 x${device.pcie_link_width}`
    : null;
}

export function monitorGpuHeader(
  gpu: Pick<MonitorGpu, "device" | "label" | "ggufOnly">,
): { badge: string | undefined; titleHint: string } {
  const link = pcieLinkBadge(gpu.device);
  const backendHint = gpu.ggufOnly
    ? gpu.device.index_kind === "vulkan"
      ? "Vulkan"
      : "GGUF"
    : null;
  return {
    badge: gpu.label ?? link ?? (gpu.ggufOnly ? "GGUF" : undefined),
    titleHint: [gpu.device.name, link, backendHint].filter(Boolean).join(" · "),
  };
}

function ownVramGb(device: GpuDevice): number | null {
  const total = vramTotalGb([device]);
  const { dedicated, shared } = gpuMemoryTotalsGb([device]);
  // Same carve-out rule as carveOutVramGb.
  const borrows = sharesHostMemoryDevice(device) && (dedicated === 0 || dedicated < shared);
  return total > 0 && !borrows ? total : null;
}

export function monitorGpus(system: GpuInventories | null | undefined): MonitorGpu[] {
  const shown = displayedGpu(system);
  const main = shown?.available ? shown.devices : [];
  const extra = ggufOnlyCards(system);
  return [
    ...main.map((device, position) => {
      const ordinal = device.visible_ordinal ?? device.index ?? position;
      return {
        key: String(ordinal),
        device,
        name: shortCardName(device.name),
        label: main.length > 1 ? `GPU ${ordinal}` : null,
        ggufOnly: false,
        vramTotalGb: ownVramGb(device),
      };
    }),
    ...extra.map((device, position) => ({
      key: `gguf-${device.index_kind === "vulkan" ? "" : "native-"}${device.index ?? position}`,
      device,
      name: shortCardName(device.name),
      label: null,
      ggufOnly: true,
      vramTotalGb: ownVramGb(device),
    })),
  ];
}

export function unusableGpuNames(system: GpuInventories | null | undefined): string[] {
  if (!system?.gpu?.mismatch || displayedGpu(system)?.available) return [];
  const names = (system.gpu.physical_devices ?? []).map((card) => card.name || "GPU");
  return names.length > 0 ? names : ["GPU"];
}

export function holdsModelsInVram(cards: readonly GpuDevice[]): boolean {
  return cards.some((card) => card.shared_memory !== true && card.unified_memory !== true);
}

export interface NpuCard {
  name: string;
  driver: string | null;
  model: string | null;
  residentGb: number | null;
  loadPercent: number | null;
}

export function npuActive(
  status: Pick<NpuStatus, "hardware" | "ready"> | null | undefined,
): boolean {
  return Boolean(status?.hardware?.supported && status.ready);
}

export function npuCard(
  status: Pick<NpuStatus, "hardware" | "ready"> | null,
  entries: readonly LoadedModelEntry[],
  loadPercent: number | null | undefined,
): NpuCard | null {
  if (!npuActive(status)) return null;
  const hardware = status!.hardware;
  const row = entries.find(
    (entry) => !entry.loading && entry.detail.split(" · ")[0] === "NPU",
  );
  const driver = [
    hardware.driver === "installed" ? null : hardware.driver,
    hardware.driver_version,
  ]
    .filter(Boolean)
    .join(" ");
  return {
    name: hardware.name || "NPU",
    driver: driver || null,
    model: row ? row.label || row.name : null,
    residentGb: row?.residentMib ? row.residentMib / 1024 : null,
    loadPercent: Number.isFinite(loadPercent) ? (loadPercent as number) : null,
  };
}
