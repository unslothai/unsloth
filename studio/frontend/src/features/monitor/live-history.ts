// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Must run under node --test, which cannot resolve the "@/" alias.

import { computeStats } from "../api-monitor/stats.ts";
import type {
  ApiMonitorEntry,
  ApiMonitorModel,
  ApiMonitorQueue,
  ApiMonitorResponse,
} from "../chat/types/api.ts";
import { MONITOR_WINDOWS_MS } from "./windows.ts";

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

interface ModelRates {
  unavailable?: boolean;
  decode: number;
  prefill: number;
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
  byModel?: ReadonlyMap<string, ModelRates>;
  diskRead: number | null;
  diskWrite: number | null;
  netRecv: number | null;
  netSent: number | null;
}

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

// A sample can arrive before the server identifies its quantization. Combine
// aliases within each poll before taking peaks across different polls.
function resolveSample(
  sample: MonitorSample,
  aliases: ReadonlyMap<string, string>,
): MonitorSample {
  if (!sample.byModel) {
    return sample;
  }
  let merged: Map<string, ModelRates> | undefined;
  for (const [bare, model] of aliases) {
    const rates = sample.byModel.get(bare);
    if (!rates) {
      continue;
    }
    merged ??= new Map(sample.byModel);
    const other = merged.get(model);
    merged.delete(bare);
    merged.set(model, {
      unavailable: rates.unavailable || other?.unavailable,
      decode: rates.decode + (other?.decode ?? 0),
      prefill: rates.prefill + (other?.prefill ?? 0),
    });
  }
  return merged ? { ...sample, byModel: merged } : sample;
}

/** Buckets keep peak token rates so a short reply still shows. */
export function thinSamples(
  history: readonly MonitorSample[],
  limit: number,
  api: ApiMonitorResponse | null = null,
): MonitorSample[] {
  const aliases = modelAliases(api);
  const samples = history.map((sample) => resolveSample(sample, aliases));
  if (samples.length <= limit) {
    return samples;
  }
  // Keep the latest measured interval intact for the tile, legend and right edge.
  const thinned: MonitorSample[] =
    limit > 1 ? [samples[samples.length - 1]] : [];
  const count = samples.length - thinned.length;
  const buckets = Math.max(1, limit - thinned.length);
  for (let i = buckets; i > 0; i--) {
    const bucket = samples.slice(
      Math.floor(((i - 1) * count) / buckets),
      Math.floor((i * count) / buckets),
    );
    const last = bucket[bucket.length - 1];
    // Keep each model's peak independently. Summing these peaks would inflate the total.
    const byModel = new Map<string, ModelRates>();
    for (const sample of bucket) {
      sample.byModel?.forEach(({ decode, prefill, unavailable }, model) => {
        const prior = byModel.get(model);
        byModel.set(model, {
          unavailable: unavailable && (!prior || prior.unavailable),
          decode: Math.max(prior?.decode ?? 0, decode),
          prefill: Math.max(prior?.prefill ?? 0, prefill),
        });
      });
    }
    thinned.push({
      ...last,
      byModel,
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

function isReply(entry: ApiMonitorEntry): boolean {
  return isRequest(entry) && entry.generates_text !== false;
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

/** One wall-clock interval for all slots. A finished request replaces its
 * previous live count with the final usage, including when its slot is reused. */
export function throughputAt(
  response: ApiMonitorResponse | null,
  previous: ApiMonitorResponse | null,
): Pick<MonitorSample, "decode" | "prefill" | "byModel"> {
  if (!response || response.logging_enabled === false) {
    return { decode: null, prefill: null };
  }
  const activity = response.activity;
  const byModel = new Map<string, ModelRates>();
  function ratesFor(model: string) {
    let rates = byModel.get(model);
    if (!rates) {
      rates = { decode: 0, prefill: 0 };
      byModel.set(model, rates);
    }
    return rates;
  }
  let prefill = 0;
  let missingPrefill = false;
  for (const entry of monitorEntries(response)) {
    if (!isReply(entry) || entry.status !== "running") continue;
    const rates = ratesFor(entry.model);
    if (entry.running_phase === "prompt_processing") {
      const rate = prefillRate(entry);
      if (rate == null) {
        missingPrefill = true;
      } else {
        rates.prefill += rate;
        prefill += rate;
      }
    } else if (!activity && entry.running_phase === "token_generation") {
      // Older servers only expose running estimates. Never add terminal rates.
      rates.decode += entry.live_tok_per_sec ?? 0;
    }
  }
  const prompt = missingPrefill ? null : prefill;
  if (activity) {
    const before = previous?.activity;
    const elapsed =
      activity.sampled_at - (activity.since ?? activity.sampled_at);
    if (!before || activity.since !== before.sampled_at || !(elapsed > 0)) {
      return { decode: null, prefill: prompt, byModel: new Map() };
    }
    // Idle models drop out of the activity window. Keep their measured zero
    // even when a different model makes the combined rate unavailable.
    for (const { model } of monitorModels(response)) ratesFor(model);
    const aliases = modelAliases(response);
    for (const row of before.models) {
      const rates = ratesFor(aliases.get(row.model) ?? row.model);
      rates.decode -= row.live;
    }
    for (const row of activity.models) {
      const rates = ratesFor(aliases.get(row.model) ?? row.model);
      rates.decode += row.settled + row.live;
      if (row.unmeasured) rates.unavailable = true;
    }
    for (const rates of byModel.values()) {
      if (rates.decode < 0) rates.unavailable = true;
      rates.decode = rates.unavailable ? 0 : rates.decode / elapsed;
    }
  }
  let decode = 0;
  for (const rates of byModel.values()) {
    if (rates.unavailable) return { decode: null, prefill: prompt, byModel };
    decode += rates.decode;
  }
  return { decode, prefill: prompt, byModel };
}

export function completedInWindow(
  api: ApiMonitorResponse | null,
  windowMs: number,
) {
  const activity = api?.activity;
  if (
    !activity ||
    api?.logging_enabled === false ||
    activity.window_seconds * 1000 !== windowMs
  )
    return null;
  let completed = 0;
  let output = 0;
  let missing = 0;
  for (const row of activity.models) {
    completed += row.completed;
    output += row.output_tokens;
    missing += row.missing;
  }
  return { completed, output, missing, truncated: activity.truncated };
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
  if (queues.length === 0 || queues.length !== models.length) {
    return null;
  }
  return queues.reduce((sum, queue) => ({
    capacity: sum.capacity + queue.capacity,
    active: sum.active + queue.active,
    queued: sum.queued + queue.queued,
    free: sum.free + queue.free,
  }));
}

function serverFor(api: ApiMonitorResponse, model: string) {
  const servers = monitorModels(api);
  const exact = servers.filter((row) => row.model === model);
  const matches = exact.length
    ? exact
    : servers.filter((row) => row.model.startsWith(`${model}:`));
  return matches.length === 1 ? matches[0] : undefined;
}

// Chat and API traffic can name the same server with and without its GGUF
// variant. Keep the full serving id unless the bare id is itself a server or
// could refer to more than one loaded variant.
function modelAliases(api: ApiMonitorResponse | null) {
  const aliases = new Map<string, string>();
  if (!api) {
    return aliases;
  }
  for (const { model } of monitorModels(api)) {
    const bare = model.split(":")[0];
    if (bare && bare !== model && serverFor(api, bare)?.model === model) {
      aliases.set(bare, model);
    }
  }
  return aliases;
}

function monitorEntries(api: ApiMonitorResponse) {
  const aliases = modelAliases(api);
  return api.entries.map((entry) => {
    // The server that answered decides: a request can name an alias, or a
    // repository of which two variants are loaded.
    const model = entry.server_model ?? aliases.get(entry.model);
    return model && isRequest(entry) ? { ...entry, model } : entry;
  });
}

// A colon can also be part of a registry address, revision, or arbitrary alias.
// Split only a reported weight format. The full ID remains the series/filter key.
export function modelDisplay(id: string): {
  name: string;
  precision: string | null;
} {
  const split = id.lastIndexOf(":");
  const suffix = id.slice(split + 1);
  if (
    split > 0 &&
    /^(?:UD[-_])?(?:(?:I|T)?Q[0-9]+|(?:BF|FP?|INT|MXFP|NVFP)[0-9]+)(?:[_.-][a-z0-9]+)*$/i.test(
      suffix,
    )
  ) {
    return { name: id.slice(0, split), precision: suffix };
  }
  return { name: id, precision: null };
}

/** Remove redundant GGUF packaging from chart labels, never a distinguishing variant. */
export function modelLabel(name: string, names: readonly string[]): string {
  const short = (id: string) =>
    id
      .split("/")
      .at(-1)
      ?.replace(/-GGUF(?=:|$)/i, "") || id;
  const base = (id: string) => modelDisplay(short(id)).name;
  const others = names.filter((other) => other !== name);
  if (!others.some((other) => base(other) === base(name))) {
    return base(name);
  }
  return others.some((other) => short(other) === short(name))
    ? name
    : short(name);
}

/** Keep names in the chart window even after their requests leave the API's recent rows. */
export function chartModelNames(
  api: ApiMonitorResponse | null,
  samples: readonly MonitorSample[],
): string[] {
  const names = new Set<string>();
  for (const row of api ? monitorEntries(api) : []) {
    // An image model has no line on a chart of text generation.
    if (isReply(row)) {
      names.add(row.model);
    }
  }
  for (const row of api?.activity?.models ?? []) {
    if (row.completed || row.live || row.settled) names.add(row.model);
  }
  for (const sample of samples) {
    sample.byModel?.forEach((_, model) => names.add(model));
  }
  for (const { model } of monitorModels(api)) {
    names.add(model);
  }
  for (const bare of modelAliases(api).keys()) {
    names.delete(bare);
  }
  return [...names].sort();
}

export function modelRate(
  sample: MonitorSample,
  model: string | null,
  metric: "decode" | "prefill",
): number | null {
  if (model === null) return sample[metric];
  const rates = sample.byModel?.get(model);
  if (metric === "decode" && rates?.unavailable) return null;
  return rates?.[metric] ?? (sample[metric] == null ? null : 0);
}

/** Filter the rows and their server metadata together. A historical id may have no server. */
export function scopeMonitor(
  api: ApiMonitorResponse | null,
  model: string | null,
): ApiMonitorResponse | null {
  if (!api || model === null) {
    return api;
  }
  const server = serverFor(api, model);
  const selected = server?.model ?? model;
  const entries = monitorEntries(api).filter((row) => row.model === selected);
  const active = entries.filter(
    (row) => isRequest(row) && row.status === "running",
  ).length;
  const queue = server?.queue;
  const aliases = modelAliases(api);
  return {
    ...api,
    activity: api.activity && {
      ...api.activity,
      models: api.activity.models.filter(
        (row) => (aliases.get(row.model) ?? row.model) === selected,
      ),
    },
    entries,
    active_requests: active,
    active_model: server?.model ?? null,
    additional_models: [],
    context_length: server?.context_length,
    queue,
    status:
      active || queue?.active || queue?.queued
        ? "generating"
        : server
          ? "ready"
          : "idle",
  };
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

// Concurrent requests can finish in a different order than they started.
export function lastReply(
  entries: readonly ApiMonitorEntry[],
  measured: (entry: ApiMonitorEntry) => boolean,
): ApiMonitorEntry | undefined {
  let latest: ApiMonitorEntry | undefined;
  for (const entry of entries) {
    if (!isReply(entry) || entry.status !== "completed" || !measured(entry)) {
      continue;
    }
    if (
      !latest ||
      (entry.finished_at ?? entry.updated_at) >
        (latest.finished_at ?? latest.updated_at)
    ) {
      latest = entry;
    }
  }
  return latest;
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
      .map((entry) =>
        entry.estimated_live_tokens ? null : entry.live_tok_per_sec,
      )
      .filter((rate): rate is number => rate != null);
    const counts = generating
      .map((entry) =>
        entry.estimated_live_tokens ? null : entry.live_completion_tokens,
      )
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

// The popup sparkline covers all models. Use the same observation for its
// readout, even if the request has already finished or the sample is missing.
export function popupRate(
  now: ModelNow,
  sample: MonitorSample | undefined,
  measured: boolean,
): number | null {
  if (measured) return sample?.decode ?? null;
  if (now.phase.kind === "generating") return now.phase.rate;
  return now.phase.kind === "ready" ? now.lastRate : null;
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
    requests
      .filter((entry) => entry.status === "running")
      .map((entry) => entry.model),
  );
  const [only] = running.size === 1 ? running : [];
  const loaded = monitorModels(response).map((entry) => entry.model);
  const name = phase.kind === "loading" ? phase.label : only || loaded[0];
  if (!name) {
    return null;
  }
  const resident = response && serverFor(response, name);
  const model = resident?.model ?? name;
  const last = lastReply(
    requests,
    (entry) => entry.model === model && entry.tok_per_sec != null,
  );
  return {
    name: shortName(name),
    phase,
    lastRate: last?.tok_per_sec ?? null,
    others: loaded.filter((entry) => entry !== model),
  };
}

export function recentRequests(
  response: ApiMonitorResponse | null,
  limit: number,
): ApiMonitorEntry[] {
  if (!response) {
    return [];
  }
  return monitorEntries(response)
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
    const contextLength =
      entry.context_length ??
      (response && entry.model
        ? serverFor(response, entry.model)?.context_length
        : response?.context_length);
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
        ? ((entry.estimated_live_tokens
            ? null
            : entry.live_completion_tokens) ??
          entry.completion_tokens ??
          0)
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
  /** The API Monitor pools engine-measured decode spans. */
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
    const output =
      entry.completion_tokens ??
      (entry.total_tokens != null && entry.prompt_tokens != null
        ? Math.max(0, entry.total_tokens - entry.prompt_tokens)
        : 0);
    outputTokens += output;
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
    outputRate: computeStats(requests).tokensPerSecond,
    promptRate: promptSeconds > 0 ? promptTokens / promptSeconds : null,
    reusedTokens,
    reusedRequests,
  };
}

export interface ModelRow {
  model: string;
  contextLength: number | null;
  queue: ApiMonitorQueue | null;
  running: number;
  unknownPhase: number;
  requests: number;
  lastRate: number | null;
  totals: RequestTotals;
}

export function modelRows(response: ApiMonitorResponse | null): ModelRow[] {
  if (!response) {
    return [];
  }
  // Include loaded models before their first request. Use the same identifiers
  // as the picker so a bare GGUF request doesn't create a second server row.
  const byModel = new Map<string, ApiMonitorEntry[]>();
  for (const model of chartModelNames(response, [])) {
    if (model) {
      byModel.set(model, []);
    }
  }
  for (const entry of recentRequests(response, Number.POSITIVE_INFINITY)) {
    const rows = byModel.get(entry.model);
    if (rows) {
      rows.push(entry);
    } else if (entry.model) {
      byModel.set(entry.model, [entry]);
    }
  }
  return [...byModel.entries()]
    .map(([model, entries]) => {
      const server = serverFor(response, model);
      const running = entries.filter((entry) => entry.status === "running");
      const lastDone = lastReply(entries, (entry) => entry.tok_per_sec != null);
      const live = running.find(
        (entry) =>
          !entry.estimated_live_tokens && entry.live_tok_per_sec != null,
      );
      return {
        model,
        contextLength:
          server?.context_length && server.context_length > 0
            ? server.context_length
            : null,
        queue: server?.queue ?? null,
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
