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
  ramUsedGb: number | null;
  gpus: GpuSample[];
  decode: number | null;
  prefill: number | null;
  diskRead: number | null;
  diskWrite: number | null;
  netRecv: number | null;
  netSent: number | null;
}

export const MONITOR_WINDOWS_MS = [60_000, 300_000, 900_000] as const;
export type MonitorWindowMs = (typeof MONITOR_WINDOWS_MS)[number];
const RETAIN_MS = MONITOR_WINDOWS_MS[MONITOR_WINDOWS_MS.length - 1];

/** Keeps the widest window, so switching windows never shows an empty chart. */
export function appendSample(
  samples: readonly MonitorSample[],
  sample: MonitorSample,
): MonitorSample[] {
  const cutoff = sample.t - RETAIN_MS;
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

/**
 * Aggregate token rates at one poll: every running stream counts, and a request that finished
 * since the previous poll adds its final rate for each phase that poll never saw, so a reply
 * shorter than the interval still shows without doubling one that was already on the chart.
 */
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
    const phase = seen.get(entry.id);
    if (phase !== "token_generation") {
      decode += entry.tok_per_sec ?? 0;
    }
    if (phase == null) {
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

/** The running request's window if one is in flight, else the latest that reported its usage. */
export function contextFill(
  response: ApiMonitorResponse | null,
): ContextFill | null {
  for (const entry of recentRequests(response, Number.POSITIVE_INFINITY)) {
    const contextLength =
      entry.context_length ?? response?.context_length ?? null;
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
      output: entry.completion_tokens ?? 0,
    };
  }
  return null;
}

/** Watt-hours under the power curve; a gap longer than `maxGapMs` is not integrated across. */
export function energyWh(
  samples: readonly MonitorSample[],
  gpuKey: string,
  maxGapMs = 15_000,
): number | null {
  let joules = 0;
  let measured = false;
  for (let index = 1; index < samples.length; index += 1) {
    const before = samples[index - 1].gpus.find(
      (gpu) => gpu.key === gpuKey,
    )?.powerW;
    const after = samples[index].gpus.find((gpu) => gpu.key === gpuKey)?.powerW;
    const gapMs = samples[index].t - samples[index - 1].t;
    if (before == null || after == null || gapMs <= 0 || gapMs > maxGapMs) {
      continue;
    }
    joules += ((before + after) / 2) * (gapMs / 1000);
    measured = true;
  }
  return measured ? joules / 3600 : null;
}

/** A round ceiling for a chart's y axis, so the scale does not jitter with every sample. */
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

/** Per-model figures from the recorded requests, busiest first. */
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
