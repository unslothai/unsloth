// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { normalizeDenseQuantSchemes } from "@/lib/dense-quant-schemes";
import type { MediaCard } from "@/lib/media-load-cards";
import { type MediaOffers, mediaAnswerOfPc, normalizeMediaOffers } from "@/lib/media-offers";
import {
  type ReportedOffloadFitTier,
  normalizeReportedOffloadFitTiers,
} from "@/lib/offload-fit-tiers";
import {
  type GpuIndexKind,
  type PinnableGpuContext,
  type ReconciledGpuSelection,
  type SystemGpuDevice,
  pickLoadDevice,
  pinnableGpuContext,
  reconcileGpuSelection,
  resolveGpuSelectionContext,
} from "./gpu-selection";
import {
  gpuMemoryTotalsGb,
  gpuSharedHostMemoryGb,
  largestCardMemoryGb,
  sharesHostMemory,
  sharesHostMemoryDevice,
  systemRamAvailableOutsideSharedPoolGb,
} from "./gpu-vram";
import {
  type GpuDevice,
  type SystemInfoResponse,
  fetchSystemInfo,
  getCachedSystemInfo,
  subscribeSystemInfo,
} from "./use-system";

export {
  pinnableGpuContext,
  reconcileGpuSelection,
  type GpuIndexKind,
  type PinnableGpuContext,
  type ReconciledGpuSelection,
  type SystemGpuDevice,
} from "./gpu-selection";

export interface GpuInfo {
  available: boolean;
  budgetKnown: boolean;
  sharedMemory: boolean;
  unifiedMemory: boolean;
  backend: string;
  denseQuantSupported: boolean;
  denseQuantSchemes: readonly string[];
  slowMediaRows?: Readonly<Record<string, boolean>>;
  mediaOffers?: MediaOffers | null;
  mediaGgufMaxGb?: Readonly<Record<string, number>>;
  mediaCards?: readonly MediaCard[];
  imageGgufVulkan?: boolean;
  largestCardMemoryGb?: number;
  nvfp4Diffusion: boolean;
  checkpointQuantFormats: readonly string[];
  checkpointQuantDequantOnly?: readonly string[];
  quantisedStreaming?: boolean;
  mediaCapabilitiesPending?: boolean;
  extraOffloadFitTiers?: Readonly<
    Record<string, readonly ReportedOffloadFitTier[]>
  >;
  name: string;
  memoryTotalGb: number;
  memorySharedGb: number;
  dedicatedMemoryTotalGb: number;
  maxDeviceMemoryGb: number;
  /** Lowest visible ordinal: where bare "cuda" diffusion lands. */
  loadDeviceMemoryGb: number;
  loadDeviceSharedMemory: boolean;
  loadDeviceSharesHostMemory: boolean;
  deviceCount: number;
  cpuCore: number;
  cpuThread: number;
  systemRamAvailableGb: number;
  systemRamAvailableHostGb: number;
  mediaLoadFreesGb?: number;
  sharedHostPoolGb?: number;
  systemRamAvailableKnown?: boolean;
  systemRamTotalGb: number;
  unifiedLoadBudgetGb?: number | null;
  unifiedLoadCeilingGb?: number | null;
}

/** `_APPLE_UNIFIED_MEMORY_FRACTION` in llama_cpp.py and mlx_inference.py. */
const APPLE_UNIFIED_MEMORY_FRACTION = 0.85;
/** Must match _reserve_mib("unified_memory") in diffusion_memory.py. */
const SHARED_POOL_OS_RESERVE_FRACTION = 0.2;
const SHARED_POOL_OS_RESERVE_MIN_GB = 2;

function finitePositive(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? value
    : null;
}

// A real 0 GiB free reading must not read as unknown.
function finiteNonNegative(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0
    ? value
    : null;
}

function appleUnifiedLoadBudgetGb(
  data: SystemInfoResponse | null,
  inventoryBackend: string | null | undefined,
  devices: readonly GpuDevice[],
  afterUnload = false,
): number | null {
  const metalInventory = inventoryBackend === "metal";
  if (
    (data?.device_backend !== "mlx" && !metalInventory) ||
    devices.length !== 1
  ) {
    return null;
  }
  const device = devices[0];
  const workingSetGb = finitePositive(device.metal_working_set_gb);
  if (device.shared_memory !== true || workingSetGb === null) return null;
  let freeGb =
    finiteNonNegative(device.vram_free_gb) ??
    finiteNonNegative(data?.memory?.available_gb);
  if (afterUnload && !metalInventory) {
    const usedGb = finiteNonNegative(device.vram_used_gb);
    freeGb = freeGb !== null && usedGb !== null ? freeGb + usedGb : null;
  }
  // Floored to 0.25 GiB so pickers don't re-render on drift.
  return (
    Math.floor(
      Math.min(workingSetGb, freeGb ?? workingSetGb) *
        APPLE_UNIFIED_MEMORY_FRACTION *
        4,
    ) / 4
  );
}

function dedicatedPoolFreeGb(devices: readonly GpuDevice[], afterUnload: boolean): number | null {
  let poolGb = 0;
  for (const device of devices) {
    const freeGb = finiteNonNegative(device.vram_free_gb);
    const usedGb = finiteNonNegative(device.vram_used_gb);
    if (device.vram_dedicated_gb == null || freeGb === null || usedGb === null) return null;
    poolGb += afterUnload ? freeGb + usedGb : freeGb;
  }
  return poolGb;
}

/** vram_used_gb is system-wide on shared pools, so only a dedicated part credits an unload. */
function sharedPoolLoadBudgetGb(
  data: SystemInfoResponse | null,
  totals: { dedicated: number; shared: number; total: number },
  devices: readonly GpuDevice[],
  afterUnload: boolean,
): number {
  const freeGb = finiteNonNegative(data?.memory?.available_gb);
  const reserveGb = Math.max(
    SHARED_POOL_OS_RESERVE_MIN_GB,
    totals.total * SHARED_POOL_OS_RESERVE_FRACTION,
  );
  const usableGb = Math.min(
    totals.total,
    dedicatedPoolFreeGb(devices, afterUnload) ?? totals.total,
    totals.dedicated + (freeGb ?? totals.shared) - reserveGb,
  );
  return Math.max(0, Math.floor(usableGb * 4) / 4);
}

const DEFAULT_GPU: GpuInfo = {
  available: false,
  budgetKnown: false,
  sharedMemory: false,
  unifiedMemory: false,
  backend: "",
  denseQuantSupported: false,
  denseQuantSchemes: [],
  nvfp4Diffusion: false,
  checkpointQuantFormats: [],
  checkpointQuantDequantOnly: [],
  quantisedStreaming: false,
  name: "Unknown",
  memoryTotalGb: 0,
  memorySharedGb: 0,
  dedicatedMemoryTotalGb: 0,
  maxDeviceMemoryGb: 0,
  loadDeviceMemoryGb: 0,
  loadDeviceSharedMemory: false,
  loadDeviceSharesHostMemory: false,
  deviceCount: 0,
  cpuCore: 0,
  cpuThread: 0,
  systemRamAvailableGb: 0,
  systemRamAvailableHostGb: 0,
  systemRamAvailableKnown: false,
  systemRamTotalGb: 0,
  unifiedLoadBudgetGb: null,
  unifiedLoadCeilingGb: null,
};

function mediaCardsOf(
  data: SystemInfoResponse | null,
  devices: readonly GpuDevice[],
): readonly MediaCard[] {
  return devices.flatMap((device) => {
    if (typeof device.index !== "number") return [];
    const runs = data?.media_cards?.[String(device.index)];
    const sharedMemory = device.shared_memory === true;
    return {
      index: device.index,
      memoryGb: device.memory_total_gb ?? 0,
      sharedMemory,
      sharesHostMemory: sharesHostMemory({ sharedMemory, unifiedMemory: device.unified_memory === true }),
      runs: runs && {
        denseQuantSupported: runs.dense_quant_supported === true,
        denseQuantSchemes: normalizeDenseQuantSchemes(runs.dense_quant_schemes),
        slowMediaRows: runs.slow_media_rows,
        mediaOffers: normalizeMediaOffers(runs.media_offers),
      },
    };
  });
}

/** A chip that shares the computer's memory has no memory of its own: the free RAM stays its budget. */
function mediaInventory(data: SystemInfoResponse | null) {
  if (!data?.native_media_gpu || data.gpu?.available) return data?.gpu;
  const inventory = data.inference_gpu;
  const cards = (inventory?.devices ?? []).filter((device) => !sharesHostMemoryDevice(device));
  return inventory && cards.length > 0 ? { ...inventory, devices: cards } : data.gpu;
}

function mediaPcOf(data: SystemInfoResponse): string {
  const cards = data.gpu?.devices?.length ? data.gpu.devices : (data.inference_gpu?.devices ?? []);
  return JSON.stringify([data.platform, ...cards.map((card) => card.name)]);
}

function toGpuInfo(
  data: SystemInfoResponse | null,
  source: "gpu" | "inference_gpu" = "gpu",
): GpuInfo {
  const media = data && mediaAnswerOfPc(data.media_offers, data.slow_media_rows, mediaPcOf(data));
  const base = {
    backend: data?.device_backend ?? "",
    imageGgufVulkan: data?.image_gguf_vulkan === true,
    denseQuantSupported: data?.dense_quant_supported === true,
    denseQuantSchemes: normalizeDenseQuantSchemes(data?.dense_quant_schemes),
    slowMediaRows: media?.slowRows,
    mediaOffers: media?.offers,
    mediaGgufMaxGb: data?.media_gguf_max_gb,
    nvfp4Diffusion: data?.nvfp4_diffusion === true,
    checkpointQuantFormats: normalizeDenseQuantSchemes(
      data?.checkpoint_quant_formats,
    ),
    checkpointQuantDequantOnly: normalizeDenseQuantSchemes(
      data?.checkpoint_quant_dequant_only,
    ),
    quantisedStreaming: data?.quantised_streaming === true,
    mediaCapabilitiesPending: data?.media_capabilities_pending === true,
    extraOffloadFitTiers: normalizeReportedOffloadFitTiers(
      data?.diffusers_offload_tiers,
    ),
    cpuCore: data?.cpu?.physical_count ?? 0,
    cpuThread: data?.cpu?.logical_count ?? 0,
    systemRamAvailableGb: data?.memory?.available_gb ?? 0,
    systemRamAvailableHostGb: data?.memory?.available_gb ?? 0,
    mediaLoadFreesGb: finitePositive(data?.memory?.media_load_frees_gb) ?? 0,
    systemRamAvailableKnown:
      Number.isFinite(data?.memory?.available_gb) &&
      (data?.memory?.available_gb as number) >= 0,
    systemRamTotalGb: data?.memory?.total_gb ?? 0,
  };
  const gpuData =
    source === "inference_gpu" ? (data?.inference_gpu ?? data?.gpu) : mediaInventory(data);
  const devices = gpuData?.devices ?? [];
  if (!gpuData?.available || !devices.length) {
    return { ...DEFAULT_GPU, ...base, budgetKnown: data !== null };
  }
  const runnable = devices.filter((device) =>
    source === "inference_gpu"
      ? device.no_llama_kernels !== true
      : device.no_torch_kernels !== true,
  );
  const memoryTotals = gpuMemoryTotalsGb(runnable);
  const loadDevice = pickLoadDevice(runnable);
  const appleHost =
    data?.device_backend === "mlx" || gpuData.backend === "metal";
  // A Linux APU's carve-out reads as dedicated, but the OS lives in the pool.
  const sharedPool =
    !appleHost &&
    memoryTotals.shared > 0 &&
    runnable.every(sharesHostMemoryDevice);
  const loadBudgetGb = (afterUnload: boolean) =>
    appleHost
      ? appleUnifiedLoadBudgetGb(data, gpuData.backend, devices, afterUnload)
      : sharedPool
        ? sharedPoolLoadBudgetGb(data, memoryTotals, runnable, afterUnload)
        : null;
  // Raw rows: folding first would collapse multi-socket pools.
  const sharedHostPoolGb = gpuSharedHostMemoryGb(runnable);
  return {
    ...base,
    systemRamAvailableGb: systemRamAvailableOutsideSharedPoolGb(
      base.systemRamAvailableGb,
      sharedHostPoolGb,
    ),
    sharedHostPoolGb,
    sharedMemory: memoryTotals.shared > 0 && memoryTotals.dedicated === 0,
    unifiedMemory: runnable.some((device) => device.unified_memory === true),
    available: true,
    budgetKnown: true,
    name: runnable[0]?.name ?? devices[0]?.name ?? "Unknown",
    memoryTotalGb: memoryTotals.total,
    dedicatedMemoryTotalGb: memoryTotals.dedicated,
    memorySharedGb: memoryTotals.shared,
    maxDeviceMemoryGb: runnable.reduce(
      (max, d) => Math.max(max, d.memory_total_gb ?? 0),
      0,
    ),
    largestCardMemoryGb: largestCardMemoryGb(runnable),
    loadDeviceMemoryGb: loadDevice?.memory_total_gb ?? 0,
    loadDeviceSharedMemory: loadDevice?.shared_memory === true,
    loadDeviceSharesHostMemory: sharesHostMemory({
      sharedMemory: loadDevice?.shared_memory === true,
      unifiedMemory: loadDevice?.unified_memory === true,
    }),
    deviceCount: runnable.length,
    mediaCards: source === "gpu" ? mediaCardsOf(data, runnable) : undefined,
    unifiedLoadBudgetGb: loadBudgetGb(false),
    unifiedLoadCeilingGb: loadBudgetGb(true),
  };
}

function deviceFreeMemory(device: GpuDevice) {
  const freeBytes = finiteNonNegative(device.vram_free_bytes);
  const freeGb =
    freeBytes === null ? finiteNonNegative(device.vram_free_gb) : freeBytes / 2 ** 30;
  return { memoryFreeGb: freeGb ?? 0, memoryFreeKnown: freeGb !== null };
}

function toGpuDevices(
  data: SystemInfoResponse | null,
  forDiffusion = false,
): SystemGpuDevice[] {
  const inference = data?.inference_gpu;
  if (!forDiffusion && inference?.backend === "vulkan") {
    // Never fall through to torch IDs, which Vulkan builds reject.
    if (!(inference.devices ?? []).length) return [];
    const picksAccepted = inference.gguf_gpu_ids_supported !== false;
    return (inference.devices ?? [])
      .filter((d) => typeof d.index === "number")
      .map((d) => ({
        index: d.index as number,
        indexKind: d.index_kind === "vulkan" ? ("vulkan" as const) : null,
        name: d.name ?? `GPU ${d.index}`,
        memoryTotalGb: d.memory_total_gb ?? 0,
        ...deviceFreeMemory(d),
        sharedMemory: d.shared_memory === true,
        sharedMemoryHostBackedGb: d.shared_memory_host_backed_gb,
        dedicatedMemoryReported: d.vram_dedicated_gb != null,
        unifiedMemory: d.unified_memory === true,
        pinnable: picksAccepted && d.index_kind === "vulkan",
        diffusionPinnable: false,
      }));
  }
  if (
    !forDiffusion &&
    inference?.gguf_gpu_ids_supported === true &&
    (inference.devices ?? []).length > 0 &&
    (data?.gpu?.devices ?? []).length === 0
  ) {
    return (inference.devices ?? [])
      .filter((d) => typeof d.index === "number")
      .map((d) => ({
        index: d.index as number,
        indexKind: "physical" as const,
        name: d.name ?? `GPU ${d.index}`,
        memoryTotalGb: d.memory_total_gb ?? 0,
        ...deviceFreeMemory(d),
        sharedMemory: d.shared_memory === true,
        sharedMemoryHostBackedGb: d.shared_memory_host_backed_gb,
        dedicatedMemoryReported: d.vram_dedicated_gb != null,
        unifiedMemory: d.unified_memory === true,
        pinnable: true,
        diffusionPinnable: false,
      }));
  }
  const pinnableBackend = data?.gpu?.gguf_gpu_ids_supported !== false;
  const inventory = forDiffusion ? mediaInventory(data) : data?.gpu;
  const nativeOnly = inventory !== data?.gpu;
  const diffusionBackend =
    data?.device_backend === "cuda" ||
    data?.device_backend === "rocm" ||
    (nativeOnly &&
      inventory?.backend === "cuda" &&
      inventory.gguf_gpu_ids_supported === true);
  return (inventory?.devices ?? [])
    .filter((d) => typeof d.index === "number")
    .map((d) => ({
      index: d.index as number,
      indexKind:
        d.index_kind === "physical" ||
        d.index_kind === "vulkan" ||
        d.index_kind === "cuda_device"
          ? d.index_kind
          : null,
      name: d.name ?? `GPU ${d.index}`,
      memoryTotalGb: d.memory_total_gb ?? 0,
      ...deviceFreeMemory(d),
      sharedMemory: d.shared_memory === true,
      sharedMemoryHostBackedGb: d.shared_memory_host_backed_gb,
      dedicatedMemoryReported: d.vram_dedicated_gb != null,
      pcieLinkWidth: d.pcie_link_width,
      pcieLinkGen: d.pcie_link_gen,
      unifiedMemory: d.unified_memory === true,
      noLlamaKernels: d.no_llama_kernels === true,
      // The XPU ban covers torch-xpu ordinals, not Vulkan ones.
      pinnable:
        pinnableBackend &&
        (d.index_kind === "vulkan" ||
          (data?.device_backend !== "xpu" &&
            (d.index_kind === "physical" || d.index_kind === "cuda_device"))),
      diffusionPinnable:
        diffusionBackend &&
        (d.index_kind === "physical" || d.index_kind === "cuda_device"),
      ...(nativeOnly ? { nativeOnly } : {}),
    }));
}

/** The devices llama.cpp runs on, for reading where a resident GGUF sits, never for a pick: rows are not pinnable.
 *  `inference_gpu` is its own inventory on a cross-vendor host (ROCm torch, CUDA llama.cpp), where `gpu` lists only
 *  torch's devices; elsewhere it mirrors `gpu`, which also answers for a backend that sends no `inference_gpu`. */
export function toInferenceGpuDevices(
  data: SystemInfoResponse | null,
): SystemGpuDevice[] {
  const inventory = data?.inference_gpu ?? data?.gpu;
  return (inventory?.devices ?? [])
    .filter((d) => typeof d.index === "number")
    .map((d) => ({
      index: d.index as number,
      indexKind:
        d.index_kind === "physical" ||
        d.index_kind === "vulkan" ||
        d.index_kind === "cuda_device"
          ? d.index_kind
          : null,
      name: d.name ?? `GPU ${d.index}`,
      memoryTotalGb: d.memory_total_gb ?? 0,
      ...deviceFreeMemory(d),
      sharedMemory: d.shared_memory === true,
      sharedMemoryHostBackedGb: d.shared_memory_host_backed_gb,
      unifiedMemory: d.unified_memory === true,
      pinnable: false,
      diffusionPinnable: false,
    }));
}

function sameSchemes(
  held: readonly string[],
  fresh: readonly string[],
): boolean {
  return (
    held === fresh ||
    (held.length === fresh.length &&
      held.every((scheme, index) => scheme === fresh[index]))
  );
}

/** Keep array identity: consumers memoise on it. */
export function withStableSchemes(current: GpuInfo, fresh: GpuInfo): GpuInfo {
  const keepCards =
    current.mediaCards !== fresh.mediaCards &&
    JSON.stringify(current.mediaCards) === JSON.stringify(fresh.mediaCards);
  const next = keepCards ? { ...fresh, mediaCards: current.mediaCards } : fresh;
  const keepDense =
    current.denseQuantSchemes !== next.denseQuantSchemes &&
    sameSchemes(current.denseQuantSchemes, next.denseQuantSchemes);
  const keepCheckpoint =
    current.checkpointQuantFormats !== next.checkpointQuantFormats &&
    sameSchemes(current.checkpointQuantFormats, next.checkpointQuantFormats);
  if (!keepDense && !keepCheckpoint) return next;
  return {
    ...next,
    ...(keepDense ? { denseQuantSchemes: current.denseQuantSchemes } : {}),
    ...(keepCheckpoint
      ? { checkpointQuantFormats: current.checkpointQuantFormats }
      : {}),
  };
}

const RAM_DRIFT_TOLERANCE_GB = 0.25;

export function nextGpuInfo(current: GpuInfo, next: GpuInfo): GpuInfo {
  const ramDrift = Math.max(
    Math.abs(current.systemRamAvailableGb - next.systemRamAvailableGb),
    Math.abs(current.systemRamAvailableHostGb - next.systemRamAvailableHostGb),
    Math.abs((current.mediaLoadFreesGb ?? 0) - (next.mediaLoadFreesGb ?? 0)),
  );
  const withoutLiveRam = (info: GpuInfo) =>
    JSON.stringify({
      ...info,
      systemRamAvailableGb: 0,
      systemRamAvailableHostGb: 0,
      mediaLoadFreesGb: 0,
    });
  if (
    ramDrift < RAM_DRIFT_TOLERANCE_GB &&
    withoutLiveRam(current) === withoutLiveRam(next)
  ) {
    return current;
  }
  return withStableSchemes(current, next);
}

function useGpuInfoSource(
  source: "gpu" | "inference_gpu",
  enabled = true,
): GpuInfo {
  const cachedSystem = getCachedSystemInfo();
  const [gpu, setGpu] = useState<GpuInfo>(
    cachedSystem ? toGpuInfo(cachedSystem, source) : DEFAULT_GPU,
  );
  useEffect(() => {
    if (!enabled) return;
    // No early return on cachedSystem: consumers mounting as it fills would stay default.
    let cancelled = false;
    const sync = (data: SystemInfoResponse) => {
      if (cancelled) return;
      const next = toGpuInfo(data, source);
      setGpu((current) => nextGpuInfo(current, next));
    };
    const update = () => {
      fetchSystemInfo().then((d) => {
        if (cancelled) return;
        if (!d) return;
        sync(d);
      });
    };
    const unsubscribe = subscribeSystemInfo(sync, {
      retryUnavailableVulkan: source === "inference_gpu",
    });
    update();
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [source, enabled]);
  return gpu;
}

export function useGpuInfo(enabled = true): GpuInfo {
  return useGpuInfoSource("gpu", enabled);
}

export function useInferenceGpuInfo(enabled = true): GpuInfo {
  return useGpuInfoSource("inference_gpu", enabled);
}

export function isEngineGpuDevice(device: SystemGpuDevice): boolean {
  return device.diffusionPinnable && !device.nativeOnly;
}

export function takesVramBudget(device: SystemGpuDevice): boolean {
  return !device.nativeOnly || device.diffusionPinnable;
}

export const NATIVE_GPU_HINT =
  "Which card this model loads on. Auto takes the first card. Picking a card keeps the model on that card.";
export const NATIVE_IMAGE_GPU_HINT =
  "Which card this model loads on. Auto takes the first card, and for several pictures at once may also use a second equal NVIDIA card. Picking a card keeps the model on that card.";

export function defaultEngineGpuIds(): number[] {
  const first = toGpuDevices(getCachedSystemInfo(), true).find(
    isEngineGpuDevice,
  );
  return first ? [first.index] : [0];
}

export function useGpuDevices(forDiffusion = false): SystemGpuDevice[] {
  return useSystemDevices(forDiffusion ? "diffusion" : "gguf");
}

/** `toInferenceGpuDevices` kept current: where a loaded GGUF can sit, not what a picker offers. */
export function useInferenceGpuDevices(): SystemGpuDevice[] {
  return useSystemDevices("inference");
}

type DeviceInventory = "gguf" | "diffusion" | "inference";

function devicesFor(
  data: SystemInfoResponse | null,
  inventory: DeviceInventory,
): SystemGpuDevice[] {
  return inventory === "inference"
    ? toInferenceGpuDevices(data)
    : toGpuDevices(data, inventory === "diffusion");
}

function useSystemDevices(inventory: DeviceInventory): SystemGpuDevice[] {
  const cachedSystem = getCachedSystemInfo();
  const [devices, setDevices] = useState<SystemGpuDevice[]>(
    cachedSystem ? devicesFor(cachedSystem, inventory) : [],
  );
  useEffect(() => {
    let cancelled = false;
    let lastSerialized: string | null = null;
    const sync = (data: SystemInfoResponse | null) => {
      if (cancelled) return;
      const next = devicesFor(data, inventory);
      // Compare by value, or the 3s Vulkan retry re-renders forever.
      const serialized = JSON.stringify(next);
      if (serialized === lastSerialized) return;
      lastSerialized = serialized;
      setDevices(next);
    };
    const unsubscribe = subscribeSystemInfo(sync, {
      retryUnavailableVulkan: true,
    });
    fetchSystemInfo().then(sync);
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [inventory]);
  return devices;
}

const cardOf = ({ index, indexKind, name, memoryTotalGb }: SystemGpuDevice) =>
  [index, indexKind, name, memoryTotalGb].join("|");

export function steadyGpuChoices(
  held: SystemGpuDevice[],
  devices: SystemGpuDevice[],
): SystemGpuDevice[] {
  const context = pinnableGpuContext(devices, true);
  const now = (context.ids?.length ?? 0) > 1 ? (context.devices ?? []) : [];
  return now.length === held.length &&
    now.every((device, at) => cardOf(device) === cardOf(held[at]))
    ? held
    : now;
}

export function useDiffusionGpuChoices(): SystemGpuDevice[] {
  const devices = useGpuDevices(true);
  const [held, setHeld] = useState<SystemGpuDevice[]>([]);
  const choices = steadyGpuChoices(held, devices);
  if (choices !== held) setHeld(choices);
  return choices;
}

export function gpuDeviceCacheReady(): boolean {
  const cachedSystem = getCachedSystemInfo();
  if (cachedSystem === null) {
    return false;
  }
  const inferenceGpu = cachedSystem.inference_gpu;
  return !(inferenceGpu?.backend === "vulkan" && !inferenceGpu.available);
}

export async function ensureGpuDeviceCache(): Promise<void> {
  await fetchSystemInfo();
}

export function cachedPinnableGpuIndices(
  forDiffusion = false,
): number[] | null {
  return cachedPinnableGpuContext(forDiffusion).ids;
}

export function cachedPinnableGpuIndexKind(
  forDiffusion = false,
): GpuIndexKind | null | undefined {
  return cachedPinnableGpuContext(forDiffusion).indexKind;
}

export function cachedPinnableGpuContext(
  forDiffusion = false,
  devices?: SystemGpuDevice[],
  forGguf = false,
): PinnableGpuContext {
  const cachedSystem = getCachedSystemInfo();
  const unavailableVulkan =
    cachedSystem?.inference_gpu?.backend === "vulkan" &&
    !cachedSystem.inference_gpu.available;
  return resolveGpuSelectionContext(
    cachedSystem ? (devices ?? toGpuDevices(cachedSystem)) : null,
    forDiffusion,
    unavailableVulkan ? "vulkan" : undefined,
    forGguf,
  );
}

export function reconcileCachedGpuSelection(
  ids: number[] | null,
  savedIndexKind?: GpuIndexKind | null,
  forDiffusion = false,
  forGguf = false,
): ReconciledGpuSelection {
  // A GGUF pick skips the loader's arch gate: drop unrunnable cards.
  const context = cachedPinnableGpuContext(forDiffusion, undefined, forGguf);
  return reconcileGpuSelection(
    ids,
    savedIndexKind,
    context.indexKind,
    context.ids,
  );
}
