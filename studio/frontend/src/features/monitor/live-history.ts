// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Must run under node --test, which cannot resolve the "@/" alias.

import type {
  ApiMonitorEntry,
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
}

interface ModelRates {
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

// A sample can arrive before the server identifies its quantization. Combine
// aliases within each poll before taking peaks across different polls.
function resolveSample(
  sample: MonitorSample,
  aliases: ReadonlyMap<string, string>,
): MonitorSample {
  if (!sample.byModel) return sample;
  let merged: Map<string, ModelRates> | undefined;
  for (const [bare, model] of aliases) {
    const rates = sample.byModel.get(bare);
    if (!rates) continue;
    merged ??= new Map(sample.byModel);
    const other = merged.get(model);
    merged.delete(bare);
    merged.set(model, {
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
  const size = Math.ceil(samples.length / limit);
  const thinned: MonitorSample[] = [];
  for (let end = samples.length; end > 0; end -= size) {
    const bucket = samples.slice(Math.max(0, end - size), end);
    const last = bucket[bucket.length - 1];
    // Keep each model's peak independently. Summing these peaks would inflate the total.
    const byModel = new Map<string, ModelRates>();
    for (const sample of bucket) {
      sample.byModel?.forEach(({ decode, prefill }, model) => {
        const prior = byModel.get(model);
        byModel.set(model, {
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
): Pick<MonitorSample, "decode" | "prefill" | "byModel"> {
  if (!response) {
    return { decode: null, prefill: null };
  }
  const previousServerTime = previous?.server_time ?? null;
  const seen = phasesSeen(previous);
  const byModel = new Map<string, ModelRates>();
  for (const entry of monitorEntries(response)) {
    if (!isRequest(entry)) {
      continue;
    }
    const rates = byModel.get(entry.model) ?? { decode: 0, prefill: 0 };
    if (entry.status === "running") {
      byModel.set(entry.model, rates);
      if (entry.running_phase === "token_generation") {
        rates.decode += entry.live_tok_per_sec ?? 0;
      } else if (entry.running_phase === "prompt_processing") {
        rates.prefill += prefillRate(entry) ?? 0;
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
    byModel.set(entry.model, rates);
    rates.decode += entry.tok_per_sec ?? 0;
    if (seen.get(entry.id) == null) {
      rates.prefill += entry.prompt_tok_per_sec ?? 0;
    }
  }
  let decode = 0;
  let prefill = 0;
  for (const rates of byModel.values()) {
    decode += rates.decode;
    prefill += rates.prefill;
  }
  return { decode, prefill, byModel };
}

function monitorServers(api: ApiMonitorResponse | null) {
  const servers = [...(api?.additional_models ?? [])];
  if (api?.active_model) {
    servers.push({
      model: api.active_model,
      queue: api.queue,
      context_length: api.context_length,
    });
  }
  return servers;
}

function serverFor(api: ApiMonitorResponse, model: string) {
  const servers = monitorServers(api);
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
  if (!api) return aliases;
  for (const { model } of monitorServers(api)) {
    const bare = model.split(":")[0];
    if (bare && bare !== model && serverFor(api, bare)?.model === model) {
      aliases.set(bare, model);
    }
  }
  return aliases;
}

function monitorEntries(api: ApiMonitorResponse) {
  const aliases = modelAliases(api);
  if (!aliases.size) return api.entries;
  return api.entries.map((entry) => {
    const model = aliases.get(entry.model);
    return model && isRequest(entry) ? { ...entry, model } : entry;
  });
}

/** Queue snapshots are per resident server, not per request ID. Never
 * present a partial total as the capacity of the entire selection. */
export function monitorSlots(
  api: ApiMonitorResponse | null,
  model: string | null = null,
) {
  if (!api) return null;
  if (model !== null) return serverFor(api, model)?.queue ?? null;
  const servers = monitorServers(api);
  if (!servers.length) return null;
  let active = 0;
  let capacity = 0;
  let queued = 0;
  for (const { queue } of servers) {
    if (!queue) return null;
    active += queue.active;
    capacity += queue.capacity;
    queued += queue.queued;
  }
  return { active, capacity, queued };
}

/** Remove redundant GGUF packaging from chart labels, never a distinguishing variant. */
export function modelLabel(name: string, names: readonly string[]): string {
  const short = (id: string) =>
    id
      .split("/")
      .at(-1)
      ?.replace(/-GGUF(?=:|$)/i, "") || id;
  const base = (id: string) =>
    /-GGUF:/i.test(id) ? short(id).split(":")[0] : short(id);
  const others = names.filter((other) => other !== name);
  if (!others.some((other) => base(other) === base(name))) return base(name);
  return others.some((other) => short(other) === short(name))
    ? name
    : short(name);
}

/** Keep names in the chart window even after their requests leave the API's recent rows. */
export function monitorModels(
  api: ApiMonitorResponse | null,
  samples: readonly MonitorSample[],
): string[] {
  const names = new Set<string>();
  for (const row of api?.entries ?? []) {
    if (isRequest(row)) names.add(row.model);
  }
  for (const sample of samples) {
    sample.byModel?.forEach((_, model) => names.add(model));
  }
  for (const { model } of monitorServers(api)) names.add(model);
  for (const bare of modelAliases(api).keys()) names.delete(bare);
  return [...names].sort();
}

export function modelRate(
  sample: MonitorSample,
  model: string | null,
  metric: keyof ModelRates,
): number | null {
  if (model === null || sample[metric] == null) return sample[metric];
  return sample.byModel?.get(model)?.[metric] ?? 0;
}

/** Filter the rows and their server metadata together. A historical id may have no server. */
export function scopeMonitor(
  api: ApiMonitorResponse | null,
  model: string | null,
): ApiMonitorResponse | null {
  if (!api || model === null) return api;
  const server = serverFor(api, model);
  const selected = server?.model ?? model;
  const entries = monitorEntries(api).filter((row) => row.model === selected);
  const active = entries.filter(
    (row) => isRequest(row) && row.status === "running",
  ).length;
  const queue = server?.queue;
  return {
    ...api,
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

/** Only the tile falls back to a reply. Chart samples describe current activity. */
export function generationReading(
  phase: ModelPhase,
  entries: readonly ApiMonitorEntry[],
): { rate: number; live: boolean } | null {
  if (phase.kind === "generating" && phase.rate != null) {
    return { rate: phase.rate, live: true };
  }

  // Concurrent requests can finish in a different order than they started.
  let latest = Number.NEGATIVE_INFINITY;
  let rate: number | null = null;
  for (const entry of entries) {
    if (
      !isRequest(entry) ||
      entry.status !== "completed" ||
      entry.tok_per_sec == null
    ) {
      continue;
    }
    const finished = entry.finished_at ?? entry.updated_at;
    if (finished > latest) {
      latest = finished;
      rate = entry.tok_per_sec;
    }
  }
  return rate == null ? null : { rate, live: false };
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
  return response.active_model || response.additional_models?.length
    ? { kind: "ready" }
    : { kind: "offline" };
}

export interface ModelNow {
  name: string;
  phase: ModelPhase;
  lastRate: number | null;
}

// The loaded model may add its quant (":Q4_K_M"); requests do not.
function withoutQuant(model: string): string {
  return model.replace(/:[^/\\:]*$/, "");
}

export function modelNow(response: ApiMonitorResponse | null): ModelNow | null {
  const phase = modelPhase(response);
  const requests = recentRequests(response, Number.POSITIVE_INFINITY);
  const running = new Set(
    requests.filter((entry) => entry.status === "running").map((entry) => entry.model),
  );
  const [only] = running.size === 1 ? running : [];
  const name = phase.kind === "loading" ? phase.label : only || response?.active_model;
  if (!name) {
    return null;
  }
  const model = withoutQuant(name);
  return {
    name: model.split(/[/\\]/).pop() || name,
    phase,
    lastRate:
      requests.find(
        (entry) =>
          entry.status === "completed" &&
          withoutQuant(entry.model) === model &&
          entry.tok_per_sec != null,
      )?.tok_per_sec ?? null,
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
  contextLength: number | null;
  queue: ApiMonitorQueue | null;
  running: number;
  unknownPhase: number;
  requests: number;
  lastRate: number | null;
  totals: RequestTotals;
}

export function modelRows(response: ApiMonitorResponse | null): ModelRow[] {
  if (!response) return [];
  // Include loaded models before their first request. Use the same identifiers
  // as the picker so a bare GGUF request doesn't create a second server row.
  const byModel = new Map<string, ApiMonitorEntry[]>();
  for (const model of monitorModels(response, [])) {
    if (model) byModel.set(model, []);
  }
  for (const entry of recentRequests(response, Number.POSITIVE_INFINITY)) {
    byModel.get(entry.model)?.push(entry);
  }
  return [...byModel.entries()]
    .map(([model, entries]) => {
      const server = serverFor(response, model);
      const running = entries.filter((entry) => entry.status === "running");
      const lastDone = entries.find(
        (entry) => entry.status === "completed" && entry.tok_per_sec != null,
      );
      const live = running.find((entry) => entry.live_tok_per_sec != null);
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
