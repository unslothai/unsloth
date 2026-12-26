// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface VramReportingDevice {
  vram_used_gb?: number;
}

export interface MemoryTotalDevice {
  memory_total_gb?: number;
  shared_memory?: boolean;
  shared_memory_host_backed_gb?: number | null;
  /** Linux ROCm APUs set unified_memory only; shared_memory is Windows-only. */
  unified_memory?: boolean;
}

export interface GpuMemoryTotalsGb {
  dedicated: number;
  shared: number;
  total: number;
}

export interface VramReportingGpu {
  devices?: VramReportingDevice[];
  vram_used_gb_aggregate?: number | null;
}

export function sharesHostMemoryDevice(device: MemoryTotalDevice): boolean {
  return sharesHostMemory({
    sharedMemory: device.shared_memory === true,
    unifiedMemory: device.unified_memory === true,
  });
}

/** The largest single card; a GPU on host memory counts only without a real card, and 0 is unread. */
export function largestCardMemoryGb(devices: MemoryTotalDevice[]): number {
  const cards = devices.filter((device) => !sharesHostMemoryDevice(device));
  return (cards.length ? cards : devices).reduce(
    (max, device) => Math.max(max, finiteTotalGb(device)),
    0,
  );
}

function finiteTotalGb(device: MemoryTotalDevice): number {
  const total = device.memory_total_gb ?? 0;
  return Number.isFinite(total) && total > 0 ? total : 0;
}

export function aggregateGpuMemoryTotalGb(
  devices: MemoryTotalDevice[],
): number {
  return gpuMemoryTotalsGb(devices).total;
}

export function gpuMemoryTotalsGb(
  devices: MemoryTotalDevice[],
): GpuMemoryTotalsGb {
  const size = finiteTotalGb;
  const dedicatedDevices = roundToDevicePrecision(
    devices
      .filter((device) => !sharesHostMemoryDevice(device))
      .reduce((sum, device) => sum + size(device), 0),
  );
  const sharedPool = devices
    .filter(sharesHostMemoryDevice)
    .reduce(
      (totals, device) => {
        const total = size(device);
        const hostBackedReported = device.shared_memory_host_backed_gb;
        const hostBackedKnown =
          Number.isFinite(hostBackedReported) &&
          (hostBackedReported as number) >= 0;
        const hostBacked = hostBackedKnown
          ? Math.min(total, hostBackedReported as number)
          : total;
        return {
          // shared_memory devices share one pool (max); unified_memory alone is per socket (MI300A): add.
          hostBacked:
            device.shared_memory === true
              ? Math.max(totals.hostBacked, hostBacked)
              : totals.hostBacked,
          perDevice:
            device.shared_memory === true
              ? totals.perDevice
              : totals.perDevice + hostBacked,
          reserved:
            totals.reserved + (hostBackedKnown ? total - hostBacked : 0),
        };
      },
      { hostBacked: 0, perDevice: 0, reserved: 0 },
    );
  const shared = roundToDevicePrecision(
    sharedPool.hostBacked + sharedPool.perDevice,
  );
  const dedicated = roundToDevicePrecision(
    dedicatedDevices + sharedPool.reserved,
  );
  return {
    dedicated,
    shared,
    total: roundToDevicePrecision(dedicated + shared),
  };
}

export function deviceSharedMemorySplitGb(
  device: MemoryTotalDevice,
): GpuMemoryTotalsGb | null {
  const totals = gpuMemoryTotalsGb([device]);
  return totals.shared > 0 ? totals : null;
}

export interface CarveOutVramGb {
  totalGb: number;
  freeGb: number | null;
  borrowableGb: number;
}

export function carveOutVramGb(
  devices: (MemoryTotalDevice & VramReportingDevice)[],
  usedGb: number | null,
  ramAvailableGb: number | null,
): CarveOutVramGb | null {
  // Judged on shared devices only: discrete VRAM must not make a small UMA slice a carve-out.
  const apu = gpuMemoryTotalsGb(devices.filter(sharesHostMemoryDevice));
  if (!(apu.shared > 0 && apu.dedicated >= apu.shared)) return null;
  const totals = gpuMemoryTotalsGb(devices);
  const ram =
    ramAvailableGb !== null && Number.isFinite(ramAvailableGb) && ramAvailableGb >= 0
      ? ramAvailableGb
      : Number.POSITIVE_INFINITY;
  const read = (device: VramReportingDevice) => Number.isFinite(device.vram_used_gb);
  const aggregate = usedGb !== null && Number.isFinite(usedGb) ? usedGb : null;
  let freeGb: number | null = devices.every(read) ? 0 : null;
  let spilled = aggregate === null ? 0 : Math.max(0, aggregate - totals.dedicated);
  let ownSpill = 0;
  for (const device of devices) {
    if (!read(device)) continue;
    const own = gpuMemoryTotalsGb([device]).dedicated;
    const used = device.vram_used_gb as number;
    if (freeGb !== null) freeGb += Math.max(0, own - used);
    if (sharesHostMemoryDevice(device)) ownSpill += Math.max(0, used - own);
  }
  spilled = Math.max(spilled, ownSpill);
  if (freeGb === null && aggregate !== null && apu.dedicated === totals.dedicated) {
    freeGb = Math.max(0, totals.dedicated - aggregate);
  }
  return {
    totalGb: totals.dedicated,
    freeGb: freeGb === null ? null : roundToDevicePrecision(freeGb),
    borrowableGb: roundToDevicePrecision(
      Math.max(0, Math.min(apu.shared - spilled, ram)),
    ),
  };
}

export function hardwareGpuMemoryGb(gpu: {
  vramTotalGb: number | null;
  sharedMemory?: boolean;
  unifiedMemory?: boolean;
  sharedMemoryHostBackedGb?: number | null;
}): { gb: number; integrated: boolean } | null {
  if (gpu.vramTotalGb == null) return null;
  const integrated = gpu.sharedMemory === true || gpu.unifiedMemory === true;
  const split = deviceSharedMemorySplitGb({
    memory_total_gb: gpu.vramTotalGb,
    shared_memory: gpu.sharedMemory === true,
    unified_memory: gpu.unifiedMemory === true,
    shared_memory_host_backed_gb: gpu.sharedMemoryHostBackedGb ?? null,
  });
  return {
    gb: split && split.dedicated > 0 ? split.dedicated : gpu.vramTotalGb,
    integrated,
  };
}

export function gpuSharedHostMemoryGb(devices: MemoryTotalDevice[]): number {
  return gpuMemoryTotalsGb(devices).shared;
}

export function systemRamAvailableOutsideSharedPoolGb(
  availableGb: number,
  hostBackedSharedPoolGb: number,
): number {
  const available =
    Number.isFinite(availableGb) && availableGb > 0 ? availableGb : 0;
  const shared =
    Number.isFinite(hostBackedSharedPoolGb) && hostBackedSharedPoolGb > 0
      ? hostBackedSharedPoolGb
      : 0;
  return roundToDevicePrecision(
    Math.max(0, available - shared),
  );
}

function roundToDevicePrecision(value: number): number {
  return Math.round(value * 100) / 100;
}

export interface MemoryCapacityDevice {
  memoryTotalGb: number;
  sharedMemory: boolean;
  sharedMemoryHostBackedGb?: number | null;
  unifiedMemory?: boolean;
}

export function sharesHostMemory(device: {
  sharedMemory?: boolean;
  unifiedMemory?: boolean;
}): boolean {
  return device.sharedMemory === true || device.unifiedMemory === true;
}

function budgetedGpuMemoryGb(
  devices: MemoryCapacityDevice[],
  budget: number,
): { total: number; independent: number } {
  let dedicated = 0;
  let reserved = 0;
  let partialSharedDemand = 0;
  let fullySharedDemand = 0;
  let sharedPool = 0;
  let perDevicePool = 0;
  let perDeviceDemand = 0;
  for (const device of devices) {
    const total =
      Number.isFinite(device.memoryTotalGb) && device.memoryTotalGb > 0
        ? device.memoryTotalGb
        : 0;
    const deviceCapacity = total * budget;
    if (!sharesHostMemory(device)) {
      dedicated += deviceCapacity;
      continue;
    }
    const reportedHostBacked = device.sharedMemoryHostBackedGb;
    const hostBacked =
      Number.isFinite(reportedHostBacked) &&
      (reportedHostBacked as number) >= 0
        ? Math.min(total, reportedHostBacked as number)
        : total;
    const deviceReserved = total - hostBacked;
    reserved += Math.min(deviceReserved, deviceCapacity);
    const deviceSharedDemand = Math.max(0, deviceCapacity - deviceReserved);
    if (device.sharedMemory !== true) {
      perDeviceDemand += deviceSharedDemand;
      perDevicePool += hostBacked;
      continue;
    }
    if (deviceReserved > 0) {
      partialSharedDemand += deviceSharedDemand;
    } else {
      // fully shared vulkan rows may be duplicate icd views of one physical device.
      fullySharedDemand = Math.max(fullySharedDemand, deviceSharedDemand);
    }
    sharedPool = Math.max(sharedPool, hostBacked);
  }
  return {
    total: roundToDevicePrecision(
      dedicated +
        reserved +
        Math.min(sharedPool, partialSharedDemand + fullySharedDemand) +
        Math.min(perDevicePool, perDeviceDemand),
    ),
    independent: roundToDevicePrecision(dedicated + reserved),
  };
}

export interface MemoryCapacityInput {
  pinnedDevices: MemoryCapacityDevice[];
  hostDevices?: MemoryCapacityDevice[];
  hostGpuTotalGb: number;
  hostDedicatedGpuTotalGb?: number;
  hostSharesSystemRam: boolean;
  systemRamTotalGb: number;
  unifiedMemory: boolean;
  /** False on a ROCm APU (GPU figure is a BIOS-carved window onto RAM), true on Apple. Defaults to true. */
  unifiedPoolReportedAsGpuMemory?: boolean;
  gpuBudgetFraction?: number;
}

export function resolveMemoryCapacityGb(input: MemoryCapacityInput): {
  gpuCapacityGb: number;
  totalCapacityGb: number;
  singleMemoryPool: boolean;
} {
  const pinnedTotals = gpuMemoryTotalsGb(
    input.pinnedDevices.map((device) => ({
      memory_total_gb: device.memoryTotalGb,
      // Pass both flags raw: pre-folding them made capacity disagree with totals (#11366).
      shared_memory: device.sharedMemory === true,
      unified_memory: device.unifiedMemory === true,
      shared_memory_host_backed_gb: device.sharedMemoryHostBackedGb,
    })),
  );
  const pinGoverns = pinnedTotals.total > 0;
  const hostGpuTotalGb =
    Number.isFinite(input.hostGpuTotalGb) && input.hostGpuTotalGb > 0
      ? input.hostGpuTotalGb
      : 0;
  const rawGpuCapacityGb = pinGoverns ? pinnedTotals.total : hostGpuTotalGb;
  const rawDedicatedCapacityGb = pinGoverns
    ? pinnedTotals.dedicated
    : Number.isFinite(input.hostDedicatedGpuTotalGb) &&
        (input.hostDedicatedGpuTotalGb as number) >= 0
      ? (input.hostDedicatedGpuTotalGb as number)
      : hostGpuTotalGb;
  const budget =
    typeof input.gpuBudgetFraction === "number" &&
    input.gpuBudgetFraction > 0 &&
    input.gpuBudgetFraction <= 1
      ? input.gpuBudgetFraction
      : 1;
  const capacityDevices = pinGoverns
    ? input.pinnedDevices
    : (input.hostDevices ?? []);
  const capacityDeviceTotals = gpuMemoryTotalsGb(
    capacityDevices.map((device) => ({
      memory_total_gb: device.memoryTotalGb,
      shared_memory: device.sharedMemory === true,
      unified_memory: device.unifiedMemory === true,
      shared_memory_host_backed_gb: device.sharedMemoryHostBackedGb,
    })),
  );
  const canBudgetByDevice =
    capacityDevices.length > 0 &&
    Math.abs(capacityDeviceTotals.total - rawGpuCapacityGb) <= 0.01;
  const budgetedGpuMemory = canBudgetByDevice
    ? budgetedGpuMemoryGb(capacityDevices, budget)
    : null;
  const gpuCapacityGb =
    budgetedGpuMemory?.total ??
    Math.round(rawGpuCapacityGb * budget * 100) / 100;
  const dedicatedCapacityGb =
    budgetedGpuMemory?.independent ??
    Math.round(rawDedicatedCapacityGb * budget * 100) / 100;
  const systemRamTotalGb =
    Number.isFinite(input.systemRamTotalGb) && input.systemRamTotalGb > 0
      ? input.systemRamTotalGb
      : 0;
  // Every, not some: a pin with a discrete card still has dedicated VRAM beside RAM.
  const sharesSystemRam = pinGoverns
    ? pinnedTotals.shared > 0 && pinnedTotals.dedicated === 0
    : input.hostSharesSystemRam;
  const singleMemoryPool = input.unifiedMemory || sharesSystemRam;
  return {
    gpuCapacityGb,
    totalCapacityGb: singleMemoryPool
      ? input.unifiedMemory && input.unifiedPoolReportedAsGpuMemory !== false
        ? gpuCapacityGb
        // A capped iGPU/APU view must not be added to RAM nor replace it.
        : Math.max(gpuCapacityGb, systemRamTotalGb)
      : dedicatedCapacityGb + systemRamTotalGb,
    singleMemoryPool,
  };
}

export function gpuVramUsedIsPerDevice(
  devices: VramReportingDevice[],
): boolean {
  return (
    devices.length > 0 &&
    devices.every((device) => Number.isFinite(device.vram_used_gb))
  );
}

/** Null when unknown, never 0 (#7072). */
export function resolveGpuVramUsedGb(
  gpu: VramReportingGpu | null | undefined,
): number | null {
  const devices = gpu?.devices ?? [];
  if (gpuVramUsedIsPerDevice(devices)) {
    return devices.reduce((sum, device) => sum + (device.vram_used_gb ?? 0), 0);
  }
  const aggregate = gpu?.vram_used_gb_aggregate;
  return Number.isFinite(aggregate) ? (aggregate as number) : null;
}

/** Mirrors the loader's _CTX_FIT_VRAM_FRACTION. */
export const DEFAULT_VRAM_FRACTION = 0.97;
/** Mirrors _VRAM_FLOOR_RESERVE_MIB, in GB. */
const VRAM_FLOOR_RESERVE_GB = 512 / 1024;

/** Mirrors _vram_usable_mib. */
export function usableFreeVramGb(
  freeGb: number,
  totalGb: number,
  fraction: number,
): number {
  if (!Number.isFinite(freeGb) || freeGb <= 0) {
    return 0;
  }
  const total = Number.isFinite(totalGb) ? totalGb : 0;
  const frac =
    Number.isFinite(fraction) && fraction > 0 && fraction <= 1 ? fraction : 1;
  if (!(total > 0)) {
    return Math.max(0, freeGb * frac);
  }
  const floor = Math.min(VRAM_FLOOR_RESERVE_GB, (1 - DEFAULT_VRAM_FRACTION) * total);
  const reserve = Math.max((1 - frac) * total, floor);
  return Math.max(0, freeGb - reserve);
}

export interface FreeVramDevice {
  memoryFreeGb?: number;
  memoryTotalGb?: number;
  sharedMemory?: boolean;
  sharedMemoryHostBackedGb?: number | null;
  unifiedMemory?: boolean;
}

export interface FreeCapacityDevice extends FreeVramDevice {
  index: number;
  indexKind?: string | null;
  memoryFreeKnown?: boolean;
  dedicatedMemoryReported?: boolean;
}

export interface FreeCapacityInput {
  devices: FreeCapacityDevice[];
  pinnedGpuIds?: number[] | null;
  budgetFraction: number;
  unifiedMemory: boolean;
  unifiedPoolReportedAsGpuMemory: boolean;
  usableSystemRamGb: number;
  systemRamReserveDeficitGb: number;
  systemRamAvailableKnown?: boolean;
  loadedGpuIds?: number[] | null;
  loadedGpuIndexKind?: string | null;
}

export interface FreeCapacityGb {
  gb: number;
  known: boolean;
  reserveDeficitGb: number;
}

/** On a non-Apple unified pool, free memory is the host's, not the device window's. */
export function resolveFreeGpuCapacityGb({
  devices,
  pinnedGpuIds,
  budgetFraction,
  unifiedMemory,
  unifiedPoolReportedAsGpuMemory,
  usableSystemRamGb,
  systemRamReserveDeficitGb,
  systemRamAvailableKnown,
  loadedGpuIds,
  loadedGpuIndexKind,
}: FreeCapacityInput): FreeCapacityGb {
  const pinned =
    pinnedGpuIds && pinnedGpuIds.length > 0
      ? devices.filter((device) => pinnedGpuIds.includes(device.index))
      : devices;
  const dedicatedReported =
    pinned.length > 0 &&
    pinned.every((device) => device.dedicatedMemoryReported && device.memoryFreeKnown);
  if (unifiedMemory && !unifiedPoolReportedAsGpuMemory && !dedicatedReported) {
    return {
      gb: systemRamAvailableKnown ? usableSystemRamGb : 0,
      known: systemRamAvailableKnown === true,
      reserveDeficitGb: systemRamReserveDeficitGb,
    };
  }
  const residentDevices = loadedGpuIds?.length
    ? pinned.filter(
        (device) =>
          device.indexKind === loadedGpuIndexKind &&
          loadedGpuIds.includes(device.index),
      )
    : pinned;
  return {
    gb: aggregateUsableFreeVramGb(pinned, budgetFraction),
    known:
      pinned.length > 0 &&
      pinned.every((device) => device.memoryFreeKnown === true),
    reserveDeficitGb: aggregateVramReserveDeficitGb(
      residentDevices,
      budgetFraction,
    ),
  };
}

export function aggregateVramReserveDeficitGb(
	devices: FreeVramDevice[],
	fraction: number,
): number {
	let independent = 0;
	let shared: number | undefined;
	for (const device of devices) {
		const total = device.memoryTotalGb ?? 0;
		const free = device.memoryFreeGb ?? 0;
		if (
			!Number.isFinite(total) ||
			total <= 0 ||
			!Number.isFinite(free) ||
			free < 0
		)
			continue;
		const reserve = total - usableFreeVramGb(total, total, fraction);
		const deficit = Math.max(0, reserve - free);
		const hostBacked = device.sharedMemoryHostBackedGb;
		if (
			sharesHostMemory(device) &&
			(hostBacked == null ||
				!Number.isFinite(hostBacked) ||
				hostBacked < 0 ||
				hostBacked >= total)
		) {
			shared = Math.min(shared ?? deficit, deficit);
		} else {
			independent += deficit;
		}
	}
	return independent + (shared ?? 0);
}

export function aggregateUsableFreeVramGb(
  devices: FreeVramDevice[],
  fraction: number,
): number {
  const usable = (device: FreeVramDevice) =>
    usableFreeVramGb(device.memoryFreeGb ?? 0, device.memoryTotalGb ?? 0, fraction);
  let dedicated = 0;
  let reserved = 0;
  let partialSharedDemand = 0;
  let partialSharedFree = 0;
  let fullySharedDemand = 0;
  let fullySharedFree = 0;
  for (const device of devices) {
    const deviceUsable = usable(device);
    if (!sharesHostMemory(device)) {
      dedicated += deviceUsable;
      continue;
    }
    const total =
      Number.isFinite(device.memoryTotalGb) && (device.memoryTotalGb as number) > 0
        ? (device.memoryTotalGb as number)
        : 0;
    if (total === 0) {
      fullySharedDemand = Math.max(fullySharedDemand, deviceUsable);
      fullySharedFree = Math.max(fullySharedFree, deviceUsable);
      continue;
    }
    const reportedHostBacked = device.sharedMemoryHostBackedGb;
    const hostBacked =
      Number.isFinite(reportedHostBacked) &&
      (reportedHostBacked as number) >= 0
        ? Math.min(total, reportedHostBacked as number)
        : total;
    const deviceReserved = total - hostBacked;
    const deviceCapacity = usableFreeVramGb(total, total, fraction);
    const deviceSharedCapacity = Math.max(0, deviceCapacity - deviceReserved);
    const deviceSharedDemand = Math.min(deviceUsable, deviceSharedCapacity);
    reserved += Math.min(
      deviceReserved,
      Math.max(0, deviceUsable - deviceSharedDemand),
    );
    if (deviceReserved > 0) {
      partialSharedDemand += deviceSharedDemand;
      const free =
        Number.isFinite(device.memoryFreeGb) && (device.memoryFreeGb as number) > 0
          ? (device.memoryFreeGb as number)
          : 0;
      const deviceSharedFree = Math.min(hostBacked, free);
      partialSharedFree = Math.max(partialSharedFree, deviceSharedFree);
    } else {
      fullySharedDemand = Math.max(fullySharedDemand, deviceSharedDemand);
      fullySharedFree = Math.max(fullySharedFree, deviceSharedDemand);
    }
  }
  const sharedFree = Math.max(partialSharedFree, fullySharedFree);
  return (
    Math.round(
      (dedicated +
        reserved +
        Math.min(sharedFree, partialSharedDemand + fullySharedDemand)) *
        100,
    ) / 100
  );
}
