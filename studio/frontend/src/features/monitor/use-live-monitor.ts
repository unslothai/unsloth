// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { freshPackage, sensorClock, sensorOffset, syncClock, translateGpuTrace } from "./sensor-energy";
import {
  authFetch,
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_MARK_KEY,
  AUTH_SESSION_STORED_EVENT,
} from "@/features/auth";
import { getApiMonitor } from "@/features/chat/api/chat-api";
import type { ApiMonitorResponse } from "@/features/chat/types/api";
import type { GpuDevice } from "@/hooks/use-system";
import { monitorGpus } from "@/components/monitor-cards";
import { type SystemInfoResponse, fetchSystemInfo } from "@/hooks/use-system";
import { useCallback, useEffect, useState } from "react";
import { create } from "zustand";
import { historyAvailable, useMonitorHistoryStore } from "./history-store";
import {
  type GpuSample,
  type LiveCounters,
  type MonitorSample,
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
}

// Module scope keeps history across page visits.
export const useLiveMonitorStore = create<LiveMonitorState>(() => ({
  samples: [],
  system: null,
  counters: null,
  api: null,
  failures: 0,
  systemFailures: 0,
}));

// The store outlives the page. A late poll must not put a previous account's
// request history back after logout, including a change made in another tab.
let accountGeneration = 0;
function resetAccount() {
  accountGeneration++;
  useLiveMonitorStore.setState(useLiveMonitorStore.getInitialState(), true);
  useMonitorHistoryStore.setState(({ cleared }) => ({ status: null, cleared: cleared + 1 }));
}
if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, resetAccount);
  window.addEventListener(AUTH_SESSION_STORED_EVENT, resetAccount);
  window.addEventListener("storage", (event) => {
    if (event.key === AUTH_SESSION_MARK_KEY || event.key === null) resetAccount();
  });
}

export function historyKey(ordinal: string, device: GpuDevice): string {
  // A backend can assign the same visible slot to a different physical card.
  if (!device.uuid && !device.name && device.index_kind == null && device.memory_total_gb == null &&
      (device.index == null || device.index === Number(ordinal))) return ordinal;
  return JSON.stringify([ordinal, device.index_kind, device.index, device.name, device.memory_total_gb, device.uuid]);
}

let lastIntervalMs = 0;
let epoch = 0;
let continuous = false;

function finite(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function gpuSamples(system: SystemInfoResponse | null): GpuSample[] {
  return monitorGpus(system).map(({ key, device, ggufOnly }) => ({
    ggufOnly,
    key: historyKey(key, device),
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
  const { samples, api: previousApi } = useLiveMonitorStore.getState();
  const before = samples.at(-1);
  const gap = before !== undefined &&
    (!continuous || isPollingGap(measured - before.t, intervalMs, lastIntervalMs));
  lastIntervalMs = intervalMs;
  const { windowMs, customMinutes } = useMonitorWindowStore.getState();
  const hasHistory = historyAvailable(
    useMonitorHistoryStore.getState().status,
  );
  const windowSeconds =
    selectedWindowMs(windowMs, customMinutes, hasHistory) / 1000;
  // The store may retain the prior response after a failed poll. Only a
  // continuous activity sample can start a new token-counting interval.
  const since =
    gap || (before?.decode == null && !before?.byModel)
      ? undefined
      : previousApi?.activity?.sampled_at;
  // Only time the request carrying the server clock. System setup and
  // counter collection may perform synchronous work before the API call.
  const readApi = async () => {
    const sent = performance.now();
    const info = await withTimeout(getApiMonitor(windowSeconds, since), REQUEST_TIMEOUT_MS);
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
    const systemFailures = system ? 0 : state.systemFailures + 1;
    // Replies that finished during a gap did not all run at once.
    const rates = throughputAt(api, gap ? null : state.api);
    const memory = system?.memory;
    // Keep the sensor clock anchored across replies. Network jitter must not
    // change the duration between two hardware readings.
    const age = system?.cpu?.sample_age_ms ?? 0;
    const fresh = freshPackage(age);
    const stamp = fresh ? system?.cpu?.sampled_at_ms : undefined;
    const wallJump = previous?.mono != null &&
      (measured <= previous.t || Math.abs(measured - previous.t - (mono - previous.mono)) > 1000);
    // A missing chart point can still be covered by the sensor history.
    // Always split on an actual pause, a failed read or an unsafe clock gap.
    const reset = !previous || !system || wallJump || measured - previous.t > 15000;
    const prior = reset ? undefined : previous?.sync;
    const observation = api?.server_time ? syncClock(prior, apiReceived, latency, api.server_time * 1000) : undefined;
    const jump = observation?.jump ?? false;
    const sync = observation ?? prior;
    const gpuOffset = sync?.offset;
    // The backend may share the same cached inventory with the meter and
    // other views. Keep its publication time even without driver history.
    const gpuStamp = finite(system?.gpu?.power_sampled_at_ms ?? system?.inference_gpu?.power_sampled_at_ms);
    const gpuTime = gpuStamp == null ? undefined
      : previous?.gpuStamp === gpuStamp && !reset && !jump ? previous.gpuTime
      : Math.min(measured, gpuStamp + (gpuOffset ?? measured - gpuStamp));
    const offset = sensorOffset(sync) ?? (reset || jump ? undefined : previous?.cpuOffset);
    const clock = sensorClock(measured, stamp, fresh ? age : 0, offset);
    const sample: MonitorSample = {
      gpuOffset, gpuStamp, gpuTime, mono, sync,
      cpuTrace: stamp != null ? system?.cpu?.power_history : undefined,
      t: measured,
      cpuTime: clock.time,
      cpuOffset: clock.offset,
      ...(gap ? { gap } : {}),
      cpu: system ? finite(system.cpu?.usage_percent) : null,
      breakBefore: reset || jump,
      cpuPowerW: fresh ? finite(system?.cpu?.power_draw_w) : null,
      cpuTempC: !fresh ? null : finite(system?.cpu?.temperature_c === undefined
        ? counters?.cpu.temperature_c : system.cpu.temperature_c),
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
        retainWindowMs(useMonitorWindowStore.getState().customMinutes) + 15000,
        !jump && !reset
          ? translateGpuTrace(system?.gpu_power_history, gpuOffset) : undefined,
      ),
      // Retain inventory for warnings only. The sample above still has no readings.
      system: system ?? state.system,
      counters,
      api: api ?? state.api,
      failures: system || counters || api ? 0 : state.failures + 1,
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
  const started = performance.now();
  const generation = epoch;
  const account = accountGeneration;
  const active = () => generation === epoch && account === accountGeneration &&
    !document.hidden && pollers.size > 0;
  void poll(fastestIntervalMs(), active, continuous).finally(() => {
    inFlight = false;
    continuous = active();
    if (pollers.size > 0 && !document.hidden) {
      schedule(Math.max(100, fastestIntervalMs() - (performance.now() - started)));
    }
  });
}

function onVisibility(): void {
  if (document.hidden) {
    epoch++;
    continuous = false;
  } else {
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
  if (continuous && wait > 0 && age >= 0) {
    schedule(wait);
  } else {
    tick();
  }
}

function detachPoller(id: symbol) {
  if (!pollers.delete(id) || pollers.size > 0) return;
  epoch++;
  continuous = false;
  document.removeEventListener("visibilitychange", onVisibility);
  if (timer !== null) {
    window.clearTimeout(timer);
    timer = null;
  }
}

export function useLiveMonitorPolling(
  intervalMs: number,
  paused: boolean,
): void {
  // An interval change updates an existing subscriber. Only the last real
  // unsubscribe should discard an in-flight sample and break the energy trace.
  const [id] = useState(() => Symbol("live-monitor"));
  useEffect(() => {
    if (paused) {
      detachPoller(id);
      return;
    }
    if (pollers.size === 0) {
      document.addEventListener("visibilitychange", onVisibility);
    }
    pollers.set(id, intervalMs);
    reschedule();
  }, [id, intervalMs, paused]);
  useEffect(() => () => detachPoller(id), [id]);
}

// A paused view must retire its private snapshot on sign-out too.
export function currentMonitorSession(): number {
  return accountGeneration;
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
