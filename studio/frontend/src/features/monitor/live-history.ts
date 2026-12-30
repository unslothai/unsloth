// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Must run under node --test, which cannot resolve the "@/" alias.

import type {
  ApiMonitorEntry,
  ApiMonitorModel,
  ApiMonitorQueue,
  ApiMonitorResponse,
} from "../chat/types/api.ts";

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
  /** Set when a recorded sample averages several readings. */
  peak?: Omit<GpuSample, "key" | "peak">;
}

export interface MonitorSample {
  t: number;
  gap?: boolean;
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
  peak?: { cpu: number | null; ramUsedGb: number | null };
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

export function isPollingGap(
  waitedMs: number,
  intervalMs: number,
  previousIntervalMs: number,
): boolean {
  return waitedMs > 3 * Math.max(intervalMs, previousIntervalMs);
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
  const size = Math.ceil(samples.length / limit);
  const thinned: MonitorSample[] = [];
  for (let end = samples.length; end > 0; end -= size) {
    const bucket = samples.slice(Math.max(0, end - size), end);
    const last = bucket[bucket.length - 1];
    thinned.push({
      ...last,
      gap: bucket.some((sample) => sample.gap),
      decode: maxOf(bucket.map((sample) => sample.decode)),
      prefill: maxOf(bucket.map((sample) => sample.prefill)),
    });
  }
  return thinned.reverse();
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
    // tok_per_sec is the engine's final rate; a mid-decode poll saw only a running average.
    decode += entry.tok_per_sec ?? 0;
    if (seen.get(entry.id) == null) {
      prefill += entry.prompt_tok_per_sec ?? 0;
    }
  }
  return { decode, prefill };
}

export function monitorModels(
  response: ApiMonitorResponse | null,
): ApiMonitorModel[] {
  if (!response) {
    return [];
  }
  const { active_model: model, context_length, queue } = response;
  return [
    ...(model ? [{ model, context_length, queue }] : []),
    ...(response.additional_models ?? []),
  ];
}

export function totalQueue(
  models: readonly ApiMonitorModel[],
): ApiMonitorQueue | null {
  const queues = models.flatMap(({ queue }) => (queue ? [queue] : []));
  if (queues.length === 0) {
    return null;
  }
  return queues.reduce((sum, queue) => ({
    capacity: sum.capacity + queue.capacity,
    active: sum.active + queue.active,
    queued: sum.queued + queue.queued,
    free: sum.free + queue.free,
  }));
}

export type ModelPhase =
  | { kind: "offline" }
  | { kind: "ready" }
  | { kind: "loading"; label: string; progress: number | null }
  | { kind: "busy" }
  | {
      kind: "prefill";
      percent: number | null;
      processed: number | null;
      total: number | null;
    }
  | {
      kind: "generating";
      streams: number;
      reporting: number;
      inFlight: number;
      rate: number | null;
      tokens: number | null;
    };

/** "2/8" when only some running requests report a rate. Null at zero: every reply starts without one. */
export function partialRateCoverage(phase: ModelPhase): string | null {
  return phase.kind === "generating" &&
    phase.reporting > 0 &&
    phase.reporting < phase.inFlight
    ? `${phase.reporting}/${phase.inFlight}`
    : null;
}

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
      reporting: rates.length,
      inFlight: requests.length,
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
  if (
    requests.length > 0 ||
    (response.queue?.active ?? 0) > 0 ||
    (response.queue?.queued ?? 0) > 0 ||
    response.status === "generating"
  ) {
    return { kind: "busy" };
  }
  return monitorModels(response).length > 0
    ? { kind: "ready" }
    : { kind: "offline" };
}

export interface ModelNow {
  name: string;
  phase: ModelPhase;
  lastRate: number | null;
  others: string[];
}

// The loaded model may add its quant (":Q4_K_M"); requests do not.
function withoutQuant(model: string): string {
  return model.replace(/:[^/\\:]*$/, "");
}

function shortName(model: string): string {
  return withoutQuant(model).split(/[/\\]/).pop() || model;
}

export function modelNow(response: ApiMonitorResponse | null): ModelNow | null {
  const phase = modelPhase(response);
  const requests = recentRequests(response, Number.POSITIVE_INFINITY);
  const running = new Set(
    requests.filter((entry) => entry.status === "running").map((entry) => entry.model),
  );
  const [only] = running.size === 1 ? running : [];
  const loaded = monitorModels(response).map((entry) => entry.model);
  const name = phase.kind === "loading" ? phase.label : only || loaded[0];
  if (!name) {
    return null;
  }
  const model = withoutQuant(name);
  const short = shortName(name);
  const self = loaded.findIndex((entry) => shortName(entry) === short);
  return {
    name: short,
    phase,
    lastRate:
      requests.find(
        (entry) =>
          entry.status === "completed" &&
          withoutQuant(entry.model) === model &&
          entry.tok_per_sec != null,
      )?.tok_per_sec ?? null,
    others: loaded.filter((_, index) => index !== self),
  };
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
    // The response's context_length is the primary model's only.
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
  | "In flight"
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
    return "In flight";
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
  /** Tokens over decode time, so long replies weigh more. */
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
  unknownPhase: number;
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
        running: running.length,
        // A non-streaming request can hold a slot without reporting a phase.
        unknownPhase: running.filter((entry) => entry.running_phase == null)
          .length,
        requests: entries.length,
        lastRate: live?.live_tok_per_sec ?? lastDone?.tok_per_sec ?? null,
        totals: requestTotals(entries),
      };
    })
    .sort((a, b) => b.running - a.running || b.requests - a.requests);
}
