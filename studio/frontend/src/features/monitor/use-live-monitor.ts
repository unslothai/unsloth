// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sensorClock, syncClock, translateGpuTrace } from "./sensor-energy";
import { authFetch } from "@/features/auth";
import { getApiMonitor } from "@/features/chat/api/chat-api";
import type { ApiMonitorResponse } from "@/features/chat/types/api";
import {
  type GpuDevice,
  type SystemGpuInfo,
  type SystemInfoResponse,
  fetchSystemInfo,
} from "@/hooks/use-system";
import { useCallback, useEffect, useState } from "react";
import { create } from "zustand";
import {
  type GpuSample,
  type LiveCounters,
  type MonitorSample,
  appendSample,
  throughputAt,
} from "./live-history";
import { retainWindowMs, useMonitorWindowStore } from "./window-store";

const REQUEST_TIMEOUT_MS = 10_000;

interface LiveMonitorState {
  samples: MonitorSample[];
  system: SystemInfoResponse | null;
  counters: LiveCounters | null;
  api: ApiMonitorResponse | null;
  failures: number;
}

// Module scope keeps history across page visits.
export const useLiveMonitorStore = create<LiveMonitorState>(() => ({
  samples: [],
  system: null,
  counters: null,
  api: null,
  failures: 0,
}));

export function displayedGpu(
  system: SystemInfoResponse | null,
): SystemGpuInfo | null {
  if (!system) {
    return null;
  }
  return system.gpu?.available
    ? system.gpu
    : (system.inference_gpu ?? system.gpu ?? null);
}

export function gpuKey(device: GpuDevice, position: number): string {
  const ordinal = String(device.visible_ordinal ?? device.index ?? position);
  // A backend can assign the same visible slot to a different physical card.
  if (!device.name && device.index_kind == null && device.memory_total_gb == null &&
      (device.index == null || device.index === Number(ordinal))) return ordinal;
  return JSON.stringify([ordinal, device.index_kind, device.index, device.name, device.memory_total_gb]);
}

function finite(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function gpuSamples(system: SystemInfoResponse | null): GpuSample[] {
  const gpu = displayedGpu(system);
  if (!gpu?.available) {
    return [];
  }
  return gpu.devices.map((device, position) => ({
    key: gpuKey(device, position),
    load: finite(device.gpu_utilization_pct),
    vramUsedGb: finite(device.vram_used_gb),
    temperatureC: finite(device.temperature_c),
    powerW: finite(device.power_draw_w),
  }));
}

async function fetchCounters(): Promise<LiveCounters> {
  const response = await authFetch("/api/system/live", {
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return (await response.json()) as LiveCounters;
}

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = window.setTimeout(() => reject(new Error("timed out")), ms);
    promise.then(
      (value) => {
        window.clearTimeout(timer);
        resolve(value);
      },
      (error: unknown) => {
        window.clearTimeout(timer);
        reject(error);
      },
    );
  });
}

function settled<T>(result: PromiseSettledResult<T | null>): T | null {
  return result.status === "fulfilled" ? result.value : null;
}

async function poll(intervalMs: number, active: () => boolean, continuous: boolean): Promise<void> {
  let measured = Date.now();
  const started = performance.now();
  let mono = started, apiReceived = measured, latency = 0;
  // Only time the request carrying the server clock. System setup and
  // counter collection may perform synchronous work before the API call.
  const readApi = async () => {
    const sent = performance.now();
    const info = await withTimeout(getApiMonitor(), REQUEST_TIMEOUT_MS);
    apiReceived = Date.now();
    latency = performance.now() - sent;
    return info;
  };
  const [systemResult, countersResult, apiResult] = await Promise.allSettled([
    fetchSystemInfo({ force: true, gpuMaxAgeMs: intervalMs, powerHistory: true }).then(info => {
      measured = Date.now();
      mono = performance.now();
      return info;
    }),
    fetchCounters(),
    readApi(),
  ]);
  if (!active()) return;
  const system = settled(systemResult);
  const counters = settled(countersResult);
  const api = settled(apiResult);
  useLiveMonitorStore.setState((state) => {
    const previous = continuous ? state.samples.at(-1) : undefined;
    const rates = throughputAt(api, state.api);
    const memory = system?.memory;
    // Keep the sensor clock anchored across replies. Network jitter must not
    // change the duration between two hardware readings.
    const stamp = system?.cpu?.sampled_at_ms;
    const age = system?.cpu?.sample_age_ms ?? 0;
    const wallJump = previous?.mono != null &&
      (measured <= previous.t || Math.abs(measured - previous.t - (mono - previous.mono)) > 1000);
    const reset = !previous || measured - previous.t > 15000 || !system || wallJump;
    const prior = reset ? undefined : previous?.sync;
    const observation = api?.server_time ? syncClock(prior, apiReceived, latency, api.server_time * 1000) : undefined;
    const jump = observation?.jump ?? false;
    const sync = observation ?? prior;
    const gpuOffset = sync?.offset;
    const clock = sensorClock(measured, stamp, age, reset || jump ? undefined : previous?.cpuOffset, sync);
    const sample: MonitorSample = {
      gpuOffset, mono, sync,
      cpuTrace: stamp != null ? system?.cpu?.power_history : undefined,
      t: measured,
      cpuTime: clock.time,
      cpuOffset: clock.offset,
      cpu: system ? finite(system.cpu?.usage_percent) : null,
      breakBefore: reset || jump,
      cpuPowerW: finite(system?.cpu?.power_draw_w),
      cpuTempC: finite(system?.cpu?.temperature_c === undefined
        ? counters?.cpu.temperature_c : system.cpu.temperature_c),
      ramUsedGb:
        memory && memory.total_gb > 0
          ? Math.max(0, memory.total_gb - memory.available_gb)
          : null,
      gpus: gpuSamples(system),
      decode: rates.decode,
      prefill: rates.prefill,
      diskRead: counters?.disk?.read_bytes_per_s ?? null,
      diskWrite: counters?.disk?.write_bytes_per_s ?? null,
      netRecv: counters?.network?.recv_bytes_per_s ?? null,
      netSent: counters?.network?.sent_bytes_per_s ?? null,
    };
    return {
      samples: appendSample(
        state.samples,
        sample,
        retainWindowMs(useMonitorWindowStore.getState().customMinutes) + 15000,
        !jump && !reset && sample.gpus.length === 1
          ? translateGpuTrace(system?.gpu_power_history, gpuOffset) : undefined,
      ),
      system,
      counters,
      api: api ?? state.api,
      failures: system || counters || api ? 0 : state.failures + 1,
    };
  });
}

export function useLiveMonitorPolling(
  intervalMs: number,
  paused: boolean,
): void {
  useEffect(() => {
    if (paused) {
      return;
    }
    let cancelled = false;
    let timer: number | null = null;
    let continuous = false;
    let generation = 0;
    let inFlight = false;

    const tick = () => {
      timer = null;
      if (cancelled || document.hidden) {
        return;
      }
      inFlight = true;
      const started = performance.now();
      const token = generation;
      const active = () => !cancelled && !document.hidden && token === generation;
      void poll(intervalMs, active, continuous).finally(() => {
        continuous = active();
        inFlight = false;
        if (!(cancelled || document.hidden)) {
          timer = window.setTimeout(tick, Math.max(100, intervalMs - (performance.now() - started)));
        }
      });
    };

    const onVisibility = () => {
      if (document.hidden) {
        generation++;
        continuous = false;
        return;
      }
      if (inFlight || cancelled) {
        return;
      }
      if (timer !== null) {
        window.clearTimeout(timer);
      }
      tick();
    };

    tick();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [intervalMs, paused]);
}

export type MonitorView = "overview" | "detailed";
const VIEW_KEY = "unsloth_monitor_view";

function storedView(): MonitorView {
  try {
    return window.localStorage.getItem(VIEW_KEY) === "detailed"
      ? "detailed"
      : "overview";
  } catch {
    return "overview";
  }
}

export function useMonitorView(): [MonitorView, (view: MonitorView) => void] {
  const [view, setView] = useState<MonitorView>(storedView);
  const choose = useCallback((next: MonitorView) => {
    setView(next);
    try {
      window.localStorage.setItem(VIEW_KEY, next);
    } catch {
      // Storage blocked: kept for this visit only.
    }
  }, []);
  return [view, choose];
}
