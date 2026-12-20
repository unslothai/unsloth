// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Pure, so it runs under `node --test`, which cannot resolve the "@/" alias.

import type { ApiMonitorEntry, ApiMonitorResponse } from "../chat/types/api.ts";

export interface LiveCounters {
  sampled_at: number;
  interval_s: number | null;
  cpu: {
    name?: string | null;
    temperature_c?: number | null;
    per_core_percent: number[] | null;
    load_average: number[] | null;
  };
  disk: {
    read_bytes_per_s: number | null;
    write_bytes_per_s: number | null;
  } | null;
  network: {
    recv_bytes_per_s: number | null;
    sent_bytes_per_s: number | null;
  } | null;
  process: {
    cpu_percent: number | null;
    threads: number | null;
    /** Epoch seconds Studio started. */
    started_at?: number | null;
    processes?: LiveProcess[] | null;
  } | null;
  software?: SoftwareVersions | null;
}

export interface LiveProcess {
  pid: number;
  name: string;
  cpu_percent: number | null;
  rss_bytes: number;
  threads: number;
}

export interface SoftwareVersions {
  studio?: string | null;
  llama_cpp?: string | null;
  python?: string | null;
  os?: string | null;
  nvidia_driver?: string | null;
  cuda?: string | null;
  rocm?: string | null;
}

export interface GpuSample {
  key: string;
  load: number | null;
  vramUsedGb: number | null;
  temperatureC: number | null;
  powerW: number | null;
}

export interface MonitorSample {
  t: number;
  cpu: number | null;
  cpuTempC: number | null;
  breakBefore?: boolean;
  cpuTime?: number;
  cpuPowerW?: number | null;
  ramUsedGb: number | null;
  gpus: GpuSample[];
  decode: number | null;
  prefill: number | null;
  diskRead: number | null;
  diskWrite: number | null;
  netRecv: number | null;
  netSent: number | null;
}

export function gpuLabel(
  device: { visible_ordinal?: number; index?: number },
  position: number,
): string {
  return `GPU ${device.visible_ordinal ?? device.index ?? position}`;
}

export const MONITOR_WINDOWS_MS = [60_000, 300_000, 900_000] as const;
const RETAIN_MS = MONITOR_WINDOWS_MS[MONITOR_WINDOWS_MS.length - 1];

export function appendSample(
  samples: readonly MonitorSample[],
  sample: MonitorSample,
  retainMs: number = RETAIN_MS,
): MonitorSample[] {
  const cutoff = sample.t - retainMs;
  const kept = samples.filter(
    (entry) => entry.t >= cutoff && entry.t < sample.t,
  );
  kept.push(sample);
  return kept;
}

export function samplesInWindow(
  samples: readonly MonitorSample[],
  now: number,
  windowMs: number,
): MonitorSample[] {
  return samples.filter((sample) => sample.t >= now - windowMs);
}

/** Steps over 3x the median are a pause or hidden tab: charts break the line there. */
export function chartGapMs(times: readonly number[]): number {
  if (times.length < 3) {
    return Number.POSITIVE_INFINITY;
  }
  const steps = times
    .slice(1)
    .map((t, index) => t - times[index])
    .sort((a, b) => a - b);
  return 3 * steps[Math.floor(steps.length / 2)];
}

function maxOf(values: readonly (number | null)[]): number | null {
  let best: number | null = null;
  for (const value of values) {
    if (value != null && (best == null || value > best)) {
      best = value;
    }
  }
  return best;
}

/** Buckets keep peak token rates so a short reply still shows. */
export function thinSamples(
  samples: readonly MonitorSample[],
  limit: number,
): MonitorSample[] {
  if (samples.length <= limit) {
    return [...samples];
  }
  // Keep actual timestamps for extrema. Reserve a final point for each bucket.
  const metrics = [
    (s: MonitorSample) => s.cpuPowerW,
    (s: MonitorSample) => s.cpuTempC,
    ...samples.at(-1)!.gpus.flatMap(({key}) => [
      (s: MonitorSample) => s.gpus.find(g => g.key === key)?.powerW,
      (s: MonitorSample) => s.gpus.find(g => g.key === key)?.temperatureC,
    ]),
  ];
  const capacity = 1 + metrics.length * 2;
  const groups = limit <= capacity ? limit : Math.floor(limit / capacity);
  const size = Math.ceil(samples.length / Math.max(1, groups));
  const result: MonitorSample[] = [];
  let previous = -1;
  for (let offset = 0; offset < samples.length; offset += size) {
    const end = Math.min(offset + size, samples.length);
    const keep = new Set([end - 1]);
    if (limit > capacity) {
      for (const pick of metrics) {
        let low = Infinity, high = -Infinity, min = -1, max = -1;
        for (let i = offset; i < end; i++) {
          const value = pick(samples[i]);
          if (value == null) continue;
          if (value < low) { low = value; min = i; }
          if (value > high) { high = value; max = i; }
        }
        if (min >= 0) { keep.add(min); keep.add(max); }
      }
    }
    for (const index of [...keep].sort((a,b) => a-b)) {
      const bucket = samples.slice(previous + 1, index + 1);
      const last = samples[index];
      result.push({
        ...last,
        breakBefore: bucket.some(s => s.breakBefore || s.cpuPowerW == null && last.cpuPowerW != null),
        decode: maxOf(bucket.map(s => s.decode)),
        prefill: maxOf(bucket.map(s => s.prefill)),
      });
      previous = index;
    }
  }
  return result;

}

function isRequest(entry: ApiMonitorEntry): boolean {
  return entry.kind !== "lifecycle";
}

export function prefillRate(entry: ApiMonitorEntry): number | null {
  const progress = entry.prompt_progress;
  if (
    progress?.processed != null &&
    progress.time_ms != null &&
    progress.time_ms > 0
  ) {
    const fresh = progress.processed - (progress.cached ?? 0);
    return Math.max(0, fresh) / (progress.time_ms / 1000);
  }
  return entry.prompt_tok_per_sec ?? null;
}

function phasesSeen(
  previous: ApiMonitorResponse | null,
): Map<string, ApiMonitorEntry["running_phase"]> {
  const seen = new Map<string, ApiMonitorEntry["running_phase"]>();
  for (const entry of previous?.entries ?? []) {
    if (entry.status === "running") {
      seen.set(entry.id, entry.running_phase);
    }
  }
  return seen;
}

export function throughputAt(
  response: ApiMonitorResponse | null,
  previous: ApiMonitorResponse | null,
): { decode: number | null; prefill: number | null } {
  if (!response) {
    return { decode: null, prefill: null };
  }
  const previousServerTime = previous?.server_time ?? null;
  const seen = phasesSeen(previous);
  let decode = 0;
  let prefill = 0;
  for (const entry of response.entries) {
    if (!isRequest(entry)) {
      continue;
    }
    if (entry.status === "running") {
      if (entry.running_phase === "token_generation") {
        decode += entry.live_tok_per_sec ?? 0;
      } else if (entry.running_phase === "prompt_processing") {
        prefill += prefillRate(entry) ?? 0;
      }
      continue;
    }
    const finished = entry.finished_at;
    if (
      previousServerTime == null ||
      finished == null ||
      finished <= previousServerTime ||
      entry.status !== "completed"
    ) {
      continue;
    }
    // The final rate is the one the engine logs; a poll mid-decode saw only a running average.
    decode += entry.tok_per_sec ?? 0;
    if (seen.get(entry.id) == null) {
      prefill += entry.prompt_tok_per_sec ?? 0;
    }
  }
  return { decode, prefill };
}

export type ModelPhase =
  | { kind: "offline" }
  | { kind: "ready" }
  | { kind: "loading"; label: string; progress: number | null }
  | { kind: "queued"; count: number }
  | {
      kind: "prefill";
      percent: number | null;
      processed: number | null;
      total: number | null;
    }
  | {
      kind: "generating";
      streams: number;
      rate: number | null;
      tokens: number | null;
    };

export function modelPhase(response: ApiMonitorResponse | null): ModelPhase {
  if (!response) {
    return { kind: "offline" };
  }
  const running = response.entries.filter(
    (entry) => entry.status === "running",
  );
  const loading = running.find(
    (entry) =>
      entry.kind === "lifecycle" &&
      (entry.event === "load" || entry.event === "download"),
  );
  const requests = running.filter(isRequest);
  const generating = requests.filter(
    (entry) => entry.running_phase === "token_generation",
  );
  if (generating.length > 0) {
    const rates = generating
      .map((entry) => entry.live_tok_per_sec)
      .filter((rate): rate is number => rate != null);
    const counts = generating
      .map((entry) => entry.live_completion_tokens)
      .filter((count): count is number => count != null);
    return {
      kind: "generating",
      streams: generating.length,
      rate:
        rates.length > 0 ? rates.reduce((sum, rate) => sum + rate, 0) : null,
      tokens:
        counts.length > 0
          ? counts.reduce((sum, count) => sum + count, 0)
          : null,
    };
  }
  const reading = requests.find(
    (entry) => entry.running_phase === "prompt_processing",
  );
  if (reading) {
    const progress = reading.prompt_progress;
    return {
      kind: "prefill",
      percent: progress?.percent ?? null,
      processed: progress?.processed ?? null,
      total: progress?.total ?? null,
    };
  }
  if (loading) {
    return {
      kind: "loading",
      label: loading.model,
      progress: loading.progress ?? null,
    };
  }
  const queued = Math.max(requests.length, response.queue?.queued ?? 0);
  if (queued > 0 || response.status === "generating") {
    return { kind: "queued", count: Math.max(1, queued) };
  }
  return response.active_model ? { kind: "ready" } : { kind: "offline" };
}

export function recentRequests(
  response: ApiMonitorResponse | null,
  limit: number,
): ApiMonitorEntry[] {
  if (!response) {
    return [];
  }
  return response.entries
    .filter(isRequest)
    .sort((a, b) => b.started_at - a.started_at)
    .slice(0, limit);
}

export interface ContextFill {
  entry: ApiMonitorEntry;
  live: boolean;
  contextLength: number;
  cached: number;
  prompt: number;
  output: number;
}

export function contextFill(
  response: ApiMonitorResponse | null,
): ContextFill | null {
  const requests = recentRequests(response, Number.POSITIVE_INFINITY);
  // A running stream outranks a newer request that already finished beside it.
  const ordered = [
    ...requests.filter((entry) => entry.status === "running"),
    ...requests.filter((entry) => entry.status !== "running"),
  ];
  for (const entry of ordered) {
    // The response's context is the primary model's; a kept model's request reports its own.
    const primary = !entry.model || entry.model === response?.active_model;
    const contextLength =
      entry.context_length ??
      (primary ? response?.context_length : null) ??
      null;
    if (!contextLength || contextLength <= 0) {
      continue;
    }
    const live = entry.status === "running";
    const promptTotal = live
      ? (entry.prompt_progress?.total ?? entry.prompt_tokens ?? null)
      : (entry.prompt_tokens ?? null);
    if (promptTotal == null) {
      continue;
    }
    const cached = Math.min(
      promptTotal,
      entry.cached_prompt_tokens ??
        (live ? (entry.prompt_progress?.cached ?? 0) : 0),
    );
    return {
      entry,
      live,
      contextLength,
      cached,
      prompt: promptTotal - cached,
      output: live
        ? (entry.live_completion_tokens ?? entry.completion_tokens ?? 0)
        : (entry.completion_tokens ?? 0),
    };
  }
  return null;
}

/** Integrate independent CPU samples without bridging missed polls. */
export function cpuEnergyWh(
  total: number | null,
  before: MonitorSample | undefined,
  after: MonitorSample,
): number | null {
  const previous = before?.cpuPowerW;
  const current = after.cpuPowerW;
  if (after.breakBefore || !before || previous == null || current == null ||
      !Number.isFinite(previous) || !Number.isFinite(current) ||
      previous < 0 || current < 0) return total;
  const gap = after.t - before.t;
  if (gap <= 0 || gap > 15_000) return total;
  return (total ?? 0) + ((previous + current) / 2) * (gap / 3_600_000);
}

/** Per-GPU watt-hours; never integrates across a gap over `maxGapMs`. */
export function accumulateEnergy(
  totals: Readonly<Record<string, number>>,
  before: MonitorSample | undefined,
  after: MonitorSample,
  maxGapMs = 15_000,
): Record<string, number> {
  const gapMs = before ? after.t - before.t : 0;
  if (!before || gapMs <= 0 || gapMs > maxGapMs) {
    return totals;
  }
  let next: Record<string, number> | null = null;
  for (const gpu of after.gpus) {
    const previous = before.gpus.find((entry) => entry.key === gpu.key)?.powerW;
    if (gpu.powerW == null || previous == null) {
      continue;
    }
    next ??= { ...totals };
    next[gpu.key] =
      (next[gpu.key] ?? 0) +
      ((previous + gpu.powerW) / 2) * (gapMs / 3_600_000);
  }
  return next ?? totals;
}

export function niceCeiling(value: number, floor = 1): number {
  const target = Math.max(value, floor);
  const magnitude = 10 ** Math.floor(Math.log10(target));
  for (const step of [1, 2, 2.5, 5, 10]) {
    if (step * magnitude >= target) {
      return step * magnitude;
    }
  }
  return 10 * magnitude;
}

export function formatRate(bytesPerSecond: number | null | undefined): string {
  if (bytesPerSecond == null) {
    return "–";
  }
  const units = ["B/s", "KB/s", "MB/s", "GB/s"];
  let value = bytesPerSecond;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  const digits = value >= 100 || unit === 0 ? 0 : 1;
  return `${value.toFixed(digits)} ${units[unit]}`;
}

export function formatTokens(value: number | null | undefined): string {
  if (value == null) {
    return "–";
  }
  if (value >= 1_000_000) {
    return `${(value / 1_000_000).toFixed(1)}M`;
  }
  if (value >= 10_000) {
    return `${Math.round(value / 1000)}k`;
  }
  if (value >= 1000) {
    return `${(value / 1000).toFixed(1)}k`;
  }
  return String(Math.round(value));
}

export type RequestStatus =
  | "Queued"
  | "Reading"
  | "Generating"
  | "Done"
  | "Max tokens"
  | "Stopped"
  | "Error";

export function requestStatus(entry: ApiMonitorEntry): RequestStatus {
  if (entry.status === "running") {
    if (entry.running_phase === "token_generation") {
      return "Generating";
    }
    if (entry.running_phase === "prompt_processing") {
      return "Reading";
    }
    return "Queued";
  }
  if (entry.status === "error") {
    return "Error";
  }
  if (entry.status === "cancelled") {
    return "Stopped";
  }
  return entry.stop_reason === "length" || entry.stop_reason === "max_tokens"
    ? "Max tokens"
    : "Done";
}

export interface RequestTotals {
  requests: number;
  finished: number;
  outputTokens: number;
  /** Generated tokens over decode time, so a long reply weighs more than a short one. */
  outputRate: number | null;
  promptRate: number | null;
  reusedTokens: number;
  reusedRequests: number;
}

export function requestTotals(
  entries: readonly ApiMonitorEntry[],
): RequestTotals {
  let finished = 0;
  let outputTokens = 0;
  let decodeTokens = 0;
  let decodeSeconds = 0;
  let promptTokens = 0;
  let promptSeconds = 0;
  let reusedTokens = 0;
  let reusedRequests = 0;
  const requests = entries.filter(isRequest);
  for (const entry of requests) {
    if (entry.status === "running") {
      continue;
    }
    finished += 1;
    const output = entry.completion_tokens ?? 0;
    outputTokens += output;
    if (output > 0 && entry.tok_per_sec != null && entry.tok_per_sec > 0) {
      decodeTokens += output;
      decodeSeconds += output / entry.tok_per_sec;
    }
    const cached = entry.cached_prompt_tokens ?? 0;
    const fresh = Math.max(0, (entry.prompt_tokens ?? 0) - cached);
    if (
      fresh > 0 &&
      entry.prompt_tok_per_sec != null &&
      entry.prompt_tok_per_sec > 0
    ) {
      promptTokens += fresh;
      promptSeconds += fresh / entry.prompt_tok_per_sec;
    }
    if (cached > 0) {
      reusedTokens += cached;
      reusedRequests += 1;
    }
  }
  return {
    requests: requests.length,
    finished,
    outputTokens,
    outputRate: decodeSeconds > 0 ? decodeTokens / decodeSeconds : null,
    promptRate: promptSeconds > 0 ? promptTokens / promptSeconds : null,
    reusedTokens,
    reusedRequests,
  };
}

export interface ModelRow {
  model: string;
  running: number;
  queued: number;
  requests: number;
  lastRate: number | null;
  totals: RequestTotals;
}

export function modelRows(response: ApiMonitorResponse | null): ModelRow[] {
  const byModel = new Map<string, ApiMonitorEntry[]>();
  for (const entry of recentRequests(response, Number.POSITIVE_INFINITY)) {
    if (!entry.model) {
      continue;
    }
    byModel.set(entry.model, [...(byModel.get(entry.model) ?? []), entry]);
  }
  return [...byModel.entries()]
    .map(([model, entries]) => {
      const running = entries.filter((entry) => entry.status === "running");
      const lastDone = entries.find(
        (entry) => entry.status === "completed" && entry.tok_per_sec != null,
      );
      const live = running.find((entry) => entry.live_tok_per_sec != null);
      return {
        model,
        running: running.filter((entry) => entry.running_phase != null).length,
        queued: running.filter((entry) => entry.running_phase == null).length,
        requests: entries.length,
        lastRate: live?.live_tok_per_sec ?? lastDone?.tok_per_sec ?? null,
        totals: requestTotals(entries),
      };
    })
    .sort((a, b) => b.running - a.running || b.requests - a.requests);
}

/** Integrate raw observations before chart downsampling. */
export function windowCpuWh(samples: readonly MonitorSample[]): number | null {
  return windowEnergy(samples, -Infinity).cpuWh;
}

/** Integrate each sensor on its own time axis, clipping the first trapezoid. */
export function windowEnergy(raw: readonly MonitorSample[], start: number) {
  let cpuWh: number | null = null;
  const energyTotals: Record<string, number> = {};
  let prior: MonitorSample | undefined;
  for (let i = 1; i < raw.length; i++) {
    const a = raw[i - 1], b = raw[i];
    if (b.breakBefore || b.t <= a.t || b.t - a.t > 15000) {
      prior = undefined;
      continue;
    }
    const at = b.cpuTime ?? b.t;
    const prev = prior ?? a;
    const pt = prev.cpuTime ?? prev.t;
    if (at !== pt || b.cpuPowerW == null) {
      const wh = clippedWh(pt, at, prev.cpuPowerW, b.cpuPowerW, start);
      if (wh != null) cpuWh = (cpuWh ?? 0) + wh;
      prior = b;
    }
    if (b.t <= start) continue;
    for (const gpu of b.gpus) {
      const before = a.gpus.find(g => g.key === gpu.key);
      const wh = clippedWh(a.t, b.t, before?.powerW, gpu.powerW, start);
      if (wh != null) energyTotals[gpu.key] = (energyTotals[gpu.key] ?? 0) + wh;
    }
  }
  return { cpuWh, energyTotals };
}

function clippedWh(a: number, b: number, x: number | null | undefined,
  y: number | null | undefined, start: number) {
  if (x == null || y == null || !Number.isFinite(x) || !Number.isFinite(y) ||
      x < 0 || y < 0 || b <= a || b <= start || b - a > 15000) return null;
  const left = Math.max(a, start);
  const w = x + (y - x) * ((left - a) / (b - a));
  return ((w + y) / 2) * (b - left) / 3600000;
}
