// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { getApiMonitor } from "@/features/chat/api/chat-api";
import type { ApiMonitorResponse } from "@/features/chat/types/api";
import { monitorGpus } from "@/components/monitor-cards";
import { type SystemInfoResponse, fetchSystemInfo } from "@/hooks/use-system";
import { useCallback, useEffect, useState } from "react";
import { create } from "zustand";
import { historyAvailable, useMonitorHistoryStore } from "./history-store";
import {
  type GpuSample,
  type LiveCounters,
  type MonitorSample,
  accumulateEnergy,
  appendSample,
  isPollingGap,
  throughputAt,
} from "./live-history";
import {
  retainWindowMs,
  selectedWindowMs,
  useMonitorWindowStore,
} from "./window-store";

const REQUEST_TIMEOUT_MS = 10_000;

interface LiveMonitorState {
  samples: MonitorSample[];
  system: SystemInfoResponse | null;
  counters: LiveCounters | null;
  api: ApiMonitorResponse | null;
  failures: number;
  systemFailures: number;
  energyWh: Record<string, number>;
}

// Module scope keeps history across page visits.
export const useLiveMonitorStore = create<LiveMonitorState>(() => ({
  samples: [],
  system: null,
  counters: null,
  api: null,
  failures: 0,
  systemFailures: 0,
  energyWh: {},
}));
let lastIntervalMs = 0;

function finite(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function gpuSamples(system: SystemInfoResponse | null): GpuSample[] {
  return monitorGpus(system).map(({ key, device }) => ({
    key,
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

async function poll(intervalMs: number): Promise<void> {
  const before = useLiveMonitorStore.getState().samples.at(-1);
  const gap =
    before !== undefined &&
    isPollingGap(Date.now() - before.t, intervalMs, lastIntervalMs);
  lastIntervalMs = intervalMs;
  const { windowMs, customMinutes } = useMonitorWindowStore.getState();
  const hasHistory = historyAvailable(
    useMonitorHistoryStore.getState().status,
  );
  const windowSeconds =
    selectedWindowMs(windowMs, customMinutes, hasHistory) / 1000;
  const since =
    gap || (before?.decode == null && !before?.byModel)
      ? undefined
      : useLiveMonitorStore.getState().api?.activity?.sampled_at;
  const [systemResult, countersResult, apiResult] = await Promise.allSettled([
    fetchSystemInfo({ force: true, gpuMaxAgeMs: intervalMs }),
    fetchCounters(),
    withTimeout(getApiMonitor(windowSeconds, since), REQUEST_TIMEOUT_MS),
  ]);
  const system = settled(systemResult);
  const counters = settled(countersResult);
  const api = settled(apiResult);
  useLiveMonitorStore.setState((state) => {
    const systemFailures = system ? 0 : state.systemFailures + 1;
    if (!(system || counters || api)) {
      return { failures: state.failures + 1, systemFailures };
    }
    // Replies that finished during a gap did not all run at once.
    const rates = throughputAt(api, gap ? null : state.api);
    const memory = system?.memory;
    const sample: MonitorSample = {
      t: Date.now(),
      ...(gap ? { gap } : {}),
      cpu: system ? finite(system.cpu?.usage_percent) : null,
      cpuTempC: finite(counters?.cpu.temperature_c),
      ramUsedGb:
        memory && memory.total_gb > 0
          ? Math.max(0, memory.total_gb - memory.available_gb)
          : null,
      gpus: gpuSamples(system),
      ...rates,
      diskRead: counters?.disk?.read_bytes_per_s ?? null,
      diskWrite: counters?.disk?.write_bytes_per_s ?? null,
      netRecv: counters?.network?.recv_bytes_per_s ?? null,
      netSent: counters?.network?.sent_bytes_per_s ?? null,
    };
    return {
      samples: appendSample(
        state.samples,
        sample,
        retainWindowMs(useMonitorWindowStore.getState().customMinutes),
      ),
      energyWh: accumulateEnergy(state.energyWh, state.samples.at(-1), sample),
      system: system ?? state.system,
      counters: counters ?? state.counters,
      api: api ?? state.api,
      failures: 0,
      systemFailures,
    };
  });
}

const pollers = new Map<symbol, number>();
let timer: number | null = null;
let inFlight = false;

function fastestIntervalMs(): number {
  return Math.min(...pollers.values());
}

function schedule(delayMs: number): void {
  if (timer !== null) {
    window.clearTimeout(timer);
  }
  timer = window.setTimeout(tick, delayMs);
}

function tick(): void {
  if (timer !== null) {
    window.clearTimeout(timer);
    timer = null;
  }
  if (inFlight || pollers.size === 0 || document.hidden) {
    return;
  }
  inFlight = true;
  void poll(fastestIntervalMs()).finally(() => {
    inFlight = false;
    if (pollers.size > 0 && !document.hidden) {
      schedule(fastestIntervalMs());
    }
  });
}

function onVisibility(): void {
  if (!document.hidden) {
    tick();
  }
}

function reschedule(): void {
  if (inFlight || pollers.size === 0) {
    return;
  }
  const last = useLiveMonitorStore.getState().samples.at(-1);
  const age = last ? Date.now() - last.t : Number.POSITIVE_INFINITY;
  const wait = fastestIntervalMs() - age;
  if (wait > 0 && age >= 0) {
    schedule(wait);
  } else {
    tick();
  }
}

export function useLiveMonitorPolling(
  intervalMs: number,
  paused: boolean,
): void {
  useEffect(() => {
    if (paused) {
      return;
    }
    const id = Symbol("live-monitor");
    if (pollers.size === 0) {
      document.addEventListener("visibilitychange", onVisibility);
    }
    pollers.set(id, intervalMs);
    reschedule();
    return () => {
      pollers.delete(id);
      if (pollers.size > 0) {
        return;
      }
      document.removeEventListener("visibilitychange", onVisibility);
      if (timer !== null) {
        window.clearTimeout(timer);
        timer = null;
      }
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
