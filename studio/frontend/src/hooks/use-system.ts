// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { refreshDeviceTypeAfterSystemInfo } from "@/config/env";
import { useEffect, useMemo, useRef, useState } from "react";
import { noteGpuCards } from "../features/chat/lib/gpu-placement";
import { disposableTimeoutSignal } from "../features/hub/lib/abort-signals";
import {
  isReadingStale,
  nextFailedPolls,
  settledFailureStatus,
  shouldRetrySystemDiscovery,
  type SystemInfoStatus,
  vulkanRetryDelayMs,
} from "./system-discovery";
import type { RepairRecommendation } from "@/features/settings/components/repair-recommendation";

export interface GpuDevice {
  uuid?: string | null;
  index?: number;
  index_kind?: string;
  visible_ordinal?: number;
  name?: string;
  memory_total_gb?: number;
  vram_used_gb?: number;
  vram_free_gb?: number;
  vram_free_bytes?: number;
  vram_utilization_pct?: number | null;
  shared_memory?: boolean;
  /** A unified pool is not a VRAM ceiling. */
  unified_memory?: boolean;
  shared_memory_host_backed_gb?: number | null;
  vram_dedicated_gb?: number | null;
  no_torch_kernels?: boolean;
  no_llama_kernels?: boolean;
  metal_working_set_gb?: number | null;
  gpu_utilization_pct?: number | null;
  temperature_c?: number | null;
  power_draw_w?: number | null;
  power_limit_w?: number | null;
  pcie_link_width?: number;
  pcie_link_gen?: number;
  /** Inference inventory only. true/false: proven; else unknown. */
  is_displayed_gpu?: boolean | null;
}

export interface GpuDropout {
  name: string;
  pci_id: string;
  /** Unix seconds. */
  lost_at: number;
  returned_at: number | null;
}

export interface SystemGpuInfo {
  power_sampled_at_ms?: number;
  available: boolean;
  backend?: string;
  vram_used_gb_aggregate?: number | null;
  mismatch?: object | null;
  physical_devices?: {
    vendor?: string;
    index?: number;
    name?: string | null;
    memory_total_gb?: number | null;
  }[];
  dropouts?: GpuDropout[];
  gguf_gpu_ids_supported?: boolean;
  backend_cuda_visible_devices?: string | null;
  parent_visible_gpu_ids?: number[];
  index_kind?: string;
  devices: GpuDevice[];
}

export { aggregateGpuMemoryTotalGb } from "./gpu-vram";

export interface SystemInfoResponse {
  gpu_power_history?: [number, number][];
  memory_refreshed?: boolean;
  /** Client-set: check before showing host verdicts. */
  status: SystemInfoStatus;
  stale?: boolean;
  platform: string;
  python_version: string;
  device_backend: "cuda" | "rocm" | "cpu" | "mlx" | "xpu";
  image_gguf_vulkan?: boolean;
  native_media_gpu?: boolean;
  dense_quant_supported?: boolean;
  dense_quant_schemes?: string[];
  slow_media_rows?: Record<string, boolean>;
  /** Null until the PC has been measured; absent on older backends. */
  media_offers?: unknown[] | null;
  media_gguf_max_gb?: Record<string, number>;
  media_cards?: Record<
    string,
    {
      dense_quant_supported?: boolean;
      dense_quant_schemes?: string[];
      slow_media_rows?: Record<string, boolean>;
      media_offers?: unknown[] | null;
    }
  >;
  nvfp4_diffusion?: boolean;
  checkpoint_quant_formats?: string[];
  checkpoint_quant_dequant_only?: string[];
  int8_full_finetuning?: boolean;
  /** null: pending; {}: nothing gated. */
  lora_precision_support?: Partial<
    Record<"fp8_lora" | "gguf_int8_base", { supported: boolean; reason: string | null }>
  > | null;
  repair_recommendation?: RepairRecommendation | null;
  quantised_streaming?: boolean;
  media_capabilities_pending?: boolean;
  /** Lowercase repo ids; GiB; absent on older backends. */
  diffusers_offload_tiers?: Record<
    string,
    Array<{
      gpu_gb: number;
      system_ram_gb: number;
      requires_quantised_streaming?: boolean;
    }>
  >;
  uptime_seconds: number | null;
  cpu: {
    logical_count: number;
    physical_count: number;
    usage_percent: number;
    temperature_c?: number | null;
    power_draw_w?: number | null;
    sample_age_ms?: number | null;
    sampled_at_ms?: number | null;
    power_history?: [number, number][];
    frequency_mhz: number | null;
  };
  memory: {
    total_gb: number;
    available_gb: number;
    media_load_frees_gb?: number;
    percent_used: number;
    process_used_mb: number;
    process_tree_used_mb?: number;
    swap_total_gb?: number;
    swap_used_gb?: number;
  };
  disk: {
    total_gb: number;
    free_gb: number;
    percent_used: number;
  };
  models_disk?: {
    total_gb: number;
    free_gb: number;
    percent_used: number;
  } | null;
  gpu: SystemGpuInfo;
  inference_gpu?: SystemGpuInfo;
  plans_manual_auto_layers?: boolean;
  npu_load_percent?: number | null;
  ml_packages: {
    torch?: string;
    transformers?: string;
    mlx_lm?: string;
    mlx_vlm?: string;
  };
}

let cachedSystem: SystemInfoResponse | null = null;
let systemFetchPromise: Promise<SystemInfoResponse | null> | null = null;
let systemFetchGpuMaxAgeMs: number | undefined;
let systemFetchProbesMedia = false;
let systemFetchPowerHistory = false;
let systemFetchCpuHistory = false;
let systemFetchProbesLoraPrecision = false;
const systemSubscribers = new Set<(data: SystemInfoResponse) => void>();
let vulkanRetrySubscribers = 0;
let vulkanRetryId: number | null = null;
let vulkanRetryAttempt = 0;
let vulkanRetryDeferred = false;
// Hung requests must not hold systemFetchPromise.
const SYSTEM_FETCH_TIMEOUT_MS = 15_000;

export const DEFAULT_SYSTEM: SystemInfoResponse = {
  status: "pending",
  platform: "Unknown",
  python_version: "Unknown",
  device_backend: "cpu",
  uptime_seconds: 0,
  cpu: { logical_count: 0, physical_count: 0, usage_percent: 0, frequency_mhz: null },
  memory: { total_gb: 0, available_gb: 0, percent_used: 0, process_used_mb: 0 },
  disk: { total_gb: 0, free_gb: 0, percent_used: 0 },
  gpu: { available: false, devices: [] },
  ml_packages: {}
};

export function getCachedSystemInfo(): SystemInfoResponse | null {
  return cachedSystem;
}

export function subscribeSystemInfo(
  subscriber: (data: SystemInfoResponse) => void,
  options: { retryUnavailableVulkan?: boolean } = {},
): () => void {
  systemSubscribers.add(subscriber);
  if (options.retryUnavailableVulkan) {
    vulkanRetrySubscribers += 1;
    scheduleVulkanRetry();
  }
  return () => {
    systemSubscribers.delete(subscriber);
    if (options.retryUnavailableVulkan) {
      vulkanRetrySubscribers = Math.max(0, vulkanRetrySubscribers - 1);
      if (vulkanRetrySubscribers === 0) {
        if (vulkanRetryId !== null) window.clearTimeout(vulkanRetryId);
        vulkanRetryId = null;
        if (vulkanRetryDeferred) cancelDeferredVulkanRetry();
      }
    }
  };
}

function cancelDeferredVulkanRetry(): void {
  vulkanRetryDeferred = false;
  document.removeEventListener("visibilitychange", retryVulkanWhenVisible);
}

function retryVulkanWhenVisible(): void {
  if (document.hidden) return;
  cancelDeferredVulkanRetry();
  void fetchSystemInfo({ force: true });
}

function scheduleVulkanRetry(): void {
  if (
    !shouldRetrySystemDiscovery(
      cachedSystem === null,
      cachedSystem?.inference_gpu,
      vulkanRetrySubscribers,
    )
  ) {
    if (vulkanRetryId !== null) {
      window.clearTimeout(vulkanRetryId);
      vulkanRetryId = null;
    }
    vulkanRetryAttempt = 0;
    if (vulkanRetryDeferred) cancelDeferredVulkanRetry();
    return;
  }
  if (vulkanRetryId !== null || vulkanRetryDeferred) {
    return;
  }
  vulkanRetryId = window.setTimeout(
    () => {
      vulkanRetryId = null;
      if (document.hidden) {
        vulkanRetryDeferred = true;
        document.addEventListener("visibilitychange", retryVulkanWhenVisible);
        return;
      }
      void fetchSystemInfo({ force: true });
    },
    vulkanRetryDelayMs(vulkanRetryAttempt++),
  );
}

export function systemUrl(
  refreshMemory: boolean,
  gpuMaxAgeMs?: number,
  probeMedia = false,
  powerHistory = false,
  cpuHistory = false,
  probeLoraPrecision = false,
): string {
  const params = new URLSearchParams();
  if (refreshMemory) params.set("refresh_memory", "true");
  if (powerHistory) params.set("gpu_power_history", "true");
  else if (cpuHistory) params.set("cpu_power_history", "true");
  if (probeMedia) params.set("probe_media", "true");
  if (gpuMaxAgeMs !== undefined && Number.isFinite(gpuMaxAgeMs) && gpuMaxAgeMs > 0) {
    params.set("gpu_max_age", String(gpuMaxAgeMs / 1000));
  }
  // Backend's default probe spawns a torch-importing process.
  if (!probeLoraPrecision) params.set("probe_lora_precision", "false");
  const query = params.toString();
  return query ? `/api/system?${query}` : "/api/system";
}

export async function fetchSystemInfo({
  force = false,
  refreshMemory = false,
  gpuMaxAgeMs,
  probeMedia = false,
  powerHistory = false,
  cpuHistory = false,
  probeLoraPrecision = false,
  fresh = false,
}: {
  force?: boolean;
  refreshMemory?: boolean;
  /** Backend clamps to 1-10 s. */
  gpuMaxAgeMs?: number;
  probeMedia?: boolean;
  powerHistory?: boolean;
  cpuHistory?: boolean;
  probeLoraPrecision?: boolean;
  /** Never joins an in-flight read: it may predate the caller's change. */
  fresh?: boolean;
} = {}): Promise<SystemInfoResponse | null> {
  if (systemFetchPromise) {
    // Pending fetches with looser GPU bounds give fast polls the 10 s cache.
    const looser =
      gpuMaxAgeMs !== undefined &&
      (systemFetchGpuMaxAgeMs === undefined || systemFetchGpuMaxAgeMs > gpuMaxAgeMs);
    if (
      !refreshMemory &&
      !fresh &&
      !looser &&
      (!powerHistory || systemFetchPowerHistory) &&
      (!cpuHistory || systemFetchCpuHistory) &&
      (!probeMedia || systemFetchProbesMedia) &&
      (!probeLoraPrecision || systemFetchProbesLoraPrecision)
    ) {
      return systemFetchPromise;
    }
    await systemFetchPromise;
    return fetchSystemInfo({
      force: force || fresh,
      refreshMemory,
      gpuMaxAgeMs,
      probeMedia,
      powerHistory,
      cpuHistory,
      probeLoraPrecision,
    });
  }
  const wantsLoraPrecision =
    probeLoraPrecision && cachedSystem?.lora_precision_support === null;
  if (!force && !fresh && !refreshMemory && !probeMedia && !wantsLoraPrecision && !powerHistory && !cpuHistory && cachedSystem) {
    refreshDeviceTypeAfterSystemInfo({ detectHardware: true });
    return cachedSystem;
  }

  systemFetchGpuMaxAgeMs = gpuMaxAgeMs;
  systemFetchProbesMedia = probeMedia;
  systemFetchPowerHistory = powerHistory;
  systemFetchCpuHistory = cpuHistory || powerHistory;
  systemFetchProbesLoraPrecision = probeLoraPrecision;
  systemFetchPromise = (async () => {
    const timeout = disposableTimeoutSignal(SYSTEM_FETCH_TIMEOUT_MS);
    try {
      const res = await authFetch(
        systemUrl(refreshMemory, gpuMaxAgeMs, probeMedia, powerHistory, cpuHistory, probeLoraPrecision),
        { signal: timeout.signal },
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      cachedSystem = { ...(data as SystemInfoResponse), status: "ready" };
      noteGpuCards(cachedSystem.inference_gpu?.devices, cachedSystem.plans_manual_auto_layers);
      refreshDeviceTypeAfterSystemInfo();
      systemSubscribers.forEach((subscriber) => subscriber(cachedSystem!));
      return cachedSystem;
    } catch {
      return null;
    } finally {
      timeout.dispose();
      systemFetchPromise = null;
      systemFetchProbesMedia = false;
      systemFetchPowerHistory = false;
      systemFetchProbesLoraPrecision = false;
      scheduleVulkanRetry();
    }
  })();

  return systemFetchPromise;
}

/** Retry until answered: first probe's import can outlast its request. */
export async function probeMediaCapabilities(
  signal: AbortSignal,
  retryMs = 1000,
): Promise<void> {
  for (let attempt = 0; !signal.aborted; attempt++) {
    const info = await fetchSystemInfo(
      attempt % 4 === 0 ? { probeMedia: true } : { force: true },
    );
    if (info && info.media_capabilities_pending !== true) return;
    await new Promise((resolve) =>
      setTimeout(resolve, retryMs * 2 ** Math.min(attempt, 2)),
    );
  }
}

/** The PC was measured, by this call when nobody asked before; null after `limitMs`. */
export async function measuredSystemInfo(limitMs = 45_000): Promise<SystemInfoResponse | null> {
  const known = () =>
    cachedSystem && (cachedSystem.media_offers || cachedSystem.media_capabilities_pending !== true)
      ? cachedSystem
      : null;
  if (known()) return known();
  const limit = new AbortController();
  const timer = window.setTimeout(() => limit.abort(), limitMs);
  const ask = async () => {
    // A server that has measured already says so at once; its probe can take many seconds.
    await fetchSystemInfo();
    if (!known()) await probeMediaCapabilities(limit.signal);
  };
  await Promise.race([
    ask(),
    new Promise<void>((done) => limit.signal.addEventListener("abort", () => done(), { once: true })),
  ]);
  window.clearTimeout(timer);
  return known();
}

/** An answer somebody else asked for replaces an own one only when it says what that one did not know yet. */
export function newerSystemInfo(previous: SystemInfoResponse, info: SystemInfoResponse): SystemInfoResponse {
  const measured = previous.media_capabilities_pending === true && info.media_capabilities_pending !== true;
  return previous.status === "ready" && !measured ? previous : info;
}

interface UseSystemInfoOptions {
  pollMs?: number;
  enabled?: boolean;
  probeLoraPrecision?: boolean;
  revision?: number;
}

export function useSystemInfo({
  pollMs,
  enabled = true,
  probeLoraPrecision = false,
  revision = 0,
}: UseSystemInfoOptions = {}): SystemInfoResponse {
  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse>(cachedSystem ?? DEFAULT_SYSTEM);
  const [failedPolls, setFailedPolls] = useState(0);
  const readRevision = useRef(revision);

  useEffect(() => {
    if (!enabled) return;

    let cancelled = false;
    let inFlight = false;
    let timeoutId: number | null = null;

    const unsubscribe = subscribeSystemInfo((info) => {
      if (cancelled) return;
      setSystemInfo((previous) => newerSystemInfo(previous, info));
    });

    const update = (force: boolean, fresh = false) => {
      inFlight = true;
      void fetchSystemInfo({
        force,
        fresh,
        probeLoraPrecision,
      })
        .then((info) => {
          if (cancelled) return;
          setFailedPolls((previous) => nextFailedPolls(previous, info !== null));
          if (info) {
            setSystemInfo(info);
            return;
          }
          setSystemInfo((previous) => {
            const status = settledFailureStatus(previous.status);
            if (status !== previous.status) return { ...DEFAULT_SYSTEM, status };
            if (previous.cpu?.temperature_c == null && previous.cpu?.power_draw_w == null)
              return previous;
            return { ...previous, cpu: { ...previous.cpu, temperature_c: null,
              power_draw_w: null, sample_age_ms: null, sampled_at_ms: null } };
          });
        })
        .finally(() => {
          inFlight = false;
          if (cancelled || !pollMs) return;
          timeoutId = window.setTimeout(() => {
            timeoutId = null;
            if (!document.hidden) update(true);
          }, pollMs);
        });
    };

    const onVisibilityChange = () => {
      if (document.hidden || inFlight || cancelled) return;
      if (timeoutId !== null) window.clearTimeout(timeoutId);
      timeoutId = null;
      update(true);
    };

    update(Boolean(pollMs), readRevision.current !== revision);
    readRevision.current = revision;
    if (pollMs) document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      cancelled = true;
      unsubscribe();
      if (timeoutId !== null) window.clearTimeout(timeoutId);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [enabled, pollMs, probeLoraPrecision, revision]);

  const stale = enabled && isReadingStale(systemInfo.status, failedPolls, Boolean(pollMs));
  return useMemo(
    () => (stale ? { ...systemInfo, stale: true } : systemInfo),
    [stale, systemInfo],
  );
}
