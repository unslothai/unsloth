// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Must run under node --test, which cannot resolve the "@/" alias.

import { clippedWh, gpuInterval, integral, packagePoints, type ClockSync, type Point } from "./sensor-energy.ts";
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
  ggufOnly?: boolean;
  key: string;
  load: number | null;
  vramUsedGb: number | null;
  temperatureC: number | null;
  powerW: number | null;
  peak?: Omit<GpuSample, "key" | "peak">;
}

interface GpuEnergy {
  serverTime: boolean;
  key: string;
  previous: number;
  from: number;
  through: number;
  wh: number;
  points: Float64Array;
  // Only the most recent estimated edge matters when clipping a rolling window.
  estimatedUntil?: number;
}

interface ModelRates {
  unavailable?: boolean;
  decode: number;
  prefill: number;
}

export interface MonitorSample {
  gpuEnergy?: GpuEnergy;
  gpuOffset?: number;
  gpuTime?: number;
  gpuStamp?: number | null;
  sync?: ClockSync;
  mono?: number;
  cpuTrace?: [number, number][];
  /** The left reading is used only to clip the CPU curve of a selected window. */
  cpuWindow?: { start: number; prior?: Point };
  t: number;
  gap?: boolean;
  cpu: number | null;
  cpuTempC: number | null;
  breakBefore?: boolean;
  cpuTime?: number;
  cpuOffset?: number;
  seriesBreaks?: string[];
  cpuPowerW?: number | null;
  ramUsedGb: number | null;
  gpus: GpuSample[];
  decode: number | null;
  prefill: number | null;
  byModel?: ReadonlyMap<string, ModelRates>;
  onlyTotal?: boolean;
  /** Background history contains sparse samples or bucket means, never metering intervals. */
  recorded?: true;
  diskRead: number | null;
  diskWrite: number | null;
  netRecv: number | null;
  netSent: number | null;
  peak?: { cpu: number | null; cpuPowerW?: number | null; ramUsedGb: number | null };
}

const RETAIN_MS = MONITOR_WINDOWS_MS[MONITOR_WINDOWS_MS.length - 1];

// A correction on the viewing device moves the whole display clock. Shift
// previous display coordinates together, keeping server knots and durations
// unchanged. This runs only on a confirmed client clock step, never on jitter.
function moveDisplay(row: MonitorSample, delta: number): MonitorSample {
  const cached = row.gpuEnergy;
  const moved = { ...row, t: row.t + delta };
  if (row.cpuTime != null) moved.cpuTime = row.cpuTime + delta;
  if (row.cpuOffset != null) moved.cpuOffset = row.cpuOffset + delta;
  if (row.gpuTime != null) moved.gpuTime = row.gpuTime + delta;
  if (row.gpuOffset != null) moved.gpuOffset = row.gpuOffset + delta;
  if (cached) {
    moved.gpuEnergy = { ...cached, previous: cached.previous + delta };
    if (!cached.serverTime) {
      moved.gpuEnergy.from += delta;
      moved.gpuEnergy.through += delta;
      if (cached.estimatedUntil != null) moved.gpuEnergy.estimatedUntil = cached.estimatedUntil + delta;
      moved.gpuEnergy.points = cached.points.map((v, i) => i % 2 ? v : v + delta);
    }
  }
  return moved;
}

// Like the meter, allow one failed mapping read to be filled by the next
// hardware ring. Only restore real publications, never an interpolated poll.
function recoverMissedRead(anchor: MonitorSample, missed: MonitorSample, next: MonitorSample) {
  const trace = next.cpuTrace;
  const shift = next.cpuOffset ?? 0;
  const start = anchor.cpuTime, end = next.cpuTime;
  if (missed.breakBefore || missed.cpuOffset != null || next.breakBefore ||
      anchor.cpuPowerW == null || next.cpuPowerW == null || start == null || end == null ||
      end <= missed.t || start >= missed.t || end - start > 15000 ||
      (anchor.cpuOffset != null && shift !== anchor.cpuOffset) ||
      !Array.isArray(trace) || trace.length > 32) return;
  let last = -Infinity, first = -1, cut = -1;
  for (let i = 0; i < trace.length; i++) {
    const pair = trace[i];
    if (!Array.isArray(pair) || pair.length !== 2) return;
    const at = pair[0] + shift, watts = pair[1];
    if (!Number.isFinite(at) || !Number.isFinite(watts) || watts < 0 ||
        at <= last || at > end || (first >= 0 && at - last > 3000)) return;
    if (at === start && watts === anchor.cpuPowerW) first = i;
    if (at === end && watts !== next.cpuPowerW) return;
    if (at <= missed.t) cut = i;
    last = at;
  }
  if (first < 0 || cut < first || end - last > 3000) return;
  return {
    ...missed, cpuTime: trace[cut][0] + shift, cpuOffset: next.cpuOffset,
    cpuPowerW: trace[cut][1], cpuTrace: cut > first + 1 ? trace.slice(first+1, cut) : undefined,
  };
}

export function appendSample(
  samples: readonly MonitorSample[],
  sample: MonitorSample,
  retainMs: number = RETAIN_MS,
  trace?: [number, number][],
): MonitorSample[] {
  const last = samples.at(-1);
  if (!sample.breakBefore && sample.sync && last?.sync && last.mono != null && sample.mono != null) {
    const elapsed = sample.mono - last.mono;
    const step = Math.round(sample.t - last.t - elapsed);
    const observed = sample.sync.observedOffset;
    const before = last.sync.observedOffset;
    if (elapsed > 0 && Math.abs(step) > 2 && Math.abs(step) <= 1000 &&
        before != null && observed != null &&
        Math.abs(observed - before - step) < Math.abs(step) / 2) {
      samples = samples.map(r => moveDisplay(r, step));
    }
    // The latency filter can still be holding the old epoch. Correct the
    // translated trace until a better clock observation replaces that anchor.
    const offset = samples.at(-1)?.gpuOffset;
    if (offset != null && sample.sync.offset === last.sync.offset && sample.gpuOffset != null &&
        offset !== sample.gpuOffset) {
      const shift = offset - sample.gpuOffset;
      sample = { ...moveDisplay(sample, shift), t:sample.t };
      if (trace) trace = trace.map(([t, watts]) => [t + shift, watts]);
    }
  }
  const cutoff = sample.t - retainMs;
  const end = samples.length && samples[samples.length-1].t >= sample.t
    ? firstIndex(samples, sample.t) : samples.length;
  const kept = samples.slice(firstIndex(samples, cutoff), end);
  let previous = kept.at(-1);
  if (previous && sample.mono != null && previous.mono != null &&
      (sample.mono <= previous.mono || Math.abs(sample.t - previous.t - (sample.mono - previous.mono)) > 1000)) {
    sample = { ...sample, breakBefore: true };
  }
  // A slow first clock observation can only provide a provisional epoch.
  // Correct the entire continuous run once a faster reply pins that epoch.
  // Raw CPU knots stay in server time. Never rebase other sensors or a pause.
  const offset = sample.cpuOffset;
  if (!sample.breakBefore && offset != null && previous?.cpuOffset != null &&
      previous.cpuOffset !== offset) {
    for (let i = kept.length - 1; i >= 0; i--) {
      const row = kept[i];
      if (row.cpuTime == null || row.cpuOffset !== previous.cpuOffset) break;
      kept[i] = { ...row, cpuTime: row.cpuTime + (offset - row.cpuOffset), cpuOffset: offset };
      if (row.breakBefore) break;
    }
    previous = kept.at(-1);
  }
  if (sample.cpuTrace) {
    if (kept.length >= 2 && previous && previous.cpuPowerW == null) {
      const restored = recoverMissedRead(kept[kept.length - 2], previous, sample);
      if (restored) {
        kept[kept.length - 1] = restored;
        previous = restored;
      }
    }
    // The full ring overlaps consecutive polls. Keep only the knots that
    // are not already represented by the two dashboard observations.
    const lo = previous?.cpuTime, hi = sample.cpuTime;
    const shift = offset ?? 0;
    const inner = !sample.breakBefore && lo != null && hi != null &&
      Array.isArray(sample.cpuTrace) && sample.cpuTrace.length <= 32
      ? sample.cpuTrace.filter(pair => Array.isArray(pair) && pair[0] + shift > lo && pair[0] + shift < hi)
      : [];
    sample = { ...sample, cpuTrace: inner.length ? inner : undefined };
  }
  const energy = previous && measureGpu(previous, sample, trace);
  kept.push(energy ? { ...sample, gpuEnergy: energy } : sample);
  return kept;
}

// Only expand the clipped boundary and the unsettled tail. All full segments
// use their cached integral. Two doubles per knot preserve the driver precision.
function unpack(points: Float64Array, tailAt?: number): Point[] {
  let i = points.length - 2;
  if (tailAt == null) i = 0;
  else while (i > 0 && points[i] > tailAt) i -= 2;
  const result: Point[] = [];
  for (; i < points.length; i += 2) result.push({ at: points[i], watts: points[i+1] });
  return result;
}

function timeScale(a: MonitorSample, b: MonitorSample) {
  if (a.mono == null || b.mono == null) return 1;
  const wall = b.t - a.t;
  const elapsed = b.mono - a.mono;
  return wall > 0 && elapsed > 0 && Math.abs(wall - elapsed) > 2 ? elapsed / wall : 1;
}

// Cache only this interval, never the overlapping eight-second driver buffer.
// A rolling window needs to re-integrate just its clipped leading interval.
function primaryGpu(sample: MonitorSample): GpuSample | undefined {
  // /api/system attaches a trace to a single primary CUDA device.
  // Additional cards discovered only by llama.cpp are outside this inventory.
  let primary: GpuSample | undefined;
  for (const card of sample.gpus) {
    if (card.ggufOnly) continue;
    if (primary) return undefined;
    primary = card;
  }
  return primary;
}

function measureGpu(a: MonitorSample, b: MonitorSample, trace?: [number, number][]): GpuEnergy | null {
  if (b.breakBefore || b.t <= a.t || b.t - a.t > 15000) return null;
  const x = primaryGpu(a), y = primaryGpu(b);
  if (!x || !y || x.key !== y.key ||
      (x.powerW != null && (!Number.isFinite(x.powerW) || x.powerW < 0)) ||
      (y.powerW != null && (!Number.isFinite(y.powerW) || y.powerW < 0))) return null;
  if ((x.powerW == null || y.powerW == null) && !trace) return null;
  // Never splice a translated ring into an older, provisional client epoch.
  // Hardware knots and the retained tail share the server clock. A later
  // clock sync only moves the display window, never a measured interval.
  const serverTime = a.gpuStamp != null && b.gpuStamp != null && b.gpuOffset != null;
  const prev = a.gpuEnergy?.serverTime === serverTime ? a.gpuEnergy : undefined;
  // Only cards that actually supplied a ring need a driver fallback.
  if (!trace && !prev) return null;
  const left = serverTime ? a.gpuStamp! : a.gpuTime ?? a.t;
  const right = serverTime ? b.gpuStamp! : b.gpuTime ?? b.t;
  const offset = serverTime ? b.gpuOffset! : 0;
  const from = prev?.through ?? left;
  const carry = prev ? unpack(prev.points, from) : undefined;
  const { points, through } = gpuInterval([
    { t: a.t - offset, gpu: x.powerW, sampledAt: left },
    { t: Math.max(right, b.t - offset), gpu: y.powerW, sampledAt: right,
      gpuTrace: trace, traceOffset: offset },
  ], from, carry, true);
  // A repeated endpoint cannot close an unsettled NVML tail. Keep just
  // the knots bracketing the cut until a real measurement arrives.
  const wh = through === from ? 0 : integral(points, from, through);
  if (wh == null) return null;
  const packed = new Float64Array(points.length * 2);
  let estimatedUntil: number | undefined;
  for (let i = 0; i < points.length; i++) {
    if (i && points[i].estimated && points[i].at > from && points[i-1].at < through)
      estimatedUntil = Math.min(points[i].at, through);
    packed[i*2] = points[i].at;
    packed[i*2+1] = points[i].watts!;
  }
  return { key: y.key, previous: a.t, serverTime, from, through, wh, points: packed, estimatedUntil };
}

// Keep the package chart on the same timeline as its integral. Only expand
// the CPU series, so a package publication never creates a GPU or RAM sample.
function recoveredPackage(row: MonitorSample, after: number, end: number): Point[] {
  const points: Point[] = [];
  if (!row.cpuTrace || row.cpuTrace.length > 32 || end <= after || end - after > 15000) return points;
  for (const pair of row.cpuTrace) {
    if (!Array.isArray(pair) || pair.length !== 2) return [];
    const at = pair[0] + (row.cpuOffset ?? 0), watts = pair[1];
    if (!Number.isFinite(at) || !Number.isFinite(watts) || watts < 0) return [];
    if (at <= after || at >= end) continue;
    if (points.length && at <= points[points.length - 1].at) return [];
    points.push({at, watts});
  }
  if (row.cpuPowerW != null) points.push({at:end, watts:row.cpuPowerW});
  return points;
}

export function packageChart(samples: readonly MonitorSample[]): MonitorSample[] {
  const points: MonitorSample[] = [];
  const noDevices: GpuSample[] = [];
  const edge = samples[0]?.cpuWindow;
  for (const row of samples) {
    // Missing power belongs to the failed poll, not a stale sensor stamp.
    const at = row.cpuPowerW == null ? row.t : (row.cpuTime ?? row.t);
    const seriesBreak = row.breakBefore || row.seriesBreaks?.includes("cpuPowerW");
    const previous = points.at(-1);
    if (previous && at <= previous.t) {
      // Replaying the last good publication cannot remove a later gap.
      if (!seriesBreak && row.cpuPowerW != null) continue;
      while (points.length && points[points.length - 1].t >= at) points.pop();
    }
    if (!seriesBreak && row.cpuTrace?.length) {
      const prior = previous ? { at: previous.t, watts: previous.cpuPowerW ?? null } : edge?.prior;
      if (prior && prior.watts == null) {
        const curve = recoveredPackage(row, prior.at, at);
        for (let i = 0; i < curve.length; i++) {
          points.push({ ...row, gpus: noDevices, t: curve[i].at, cpuPowerW: curve[i].watts,
            breakBefore: !i || curve[i].at - curve[i-1].at > 3000 });
        }
        if (curve.length && row.cpuPowerW != null) continue;
      } else if (prior && at > prior.at && at - prior.at <= 15000) {
        const curve = packagePoints(prior, { at, watts: row.cpuPowerW ?? null }, row.cpuTrace, row.cpuOffset);
        for (let i = 1; i < curve.length - 1; i++) {
          points.push({ ...row, gpus: noDevices, t: curve[i].at, cpuPowerW: curve[i].watts });
        }
      }
    }
    const resume = previous && previous.cpuPowerW == null && row.cpuPowerW != null;
    points.push({ ...row, gpus: noDevices, t: at, breakBefore: resume || row.breakBefore });
  }
  return edge ? points.slice(firstIndex(points, edge.start)) : points;
}

export function samplesInWindow(
  samples: readonly MonitorSample[],
  now: number,
  windowMs: number,
): MonitorSample[] {
  const start = now - windowMs;
  const i = firstIndex(samples, start);
  // Changing the range while paused fetches history up to the server's
  // present. Anchor to the held live reading, including its fractional ms.
  const end = (samples.at(-1)?.t ?? now) > now ? firstIndex(samples, now, true) : samples.length;
  const rows = samples.slice(i, end);
  const first = rows[0], previous = samples[i - 1];
  if (first && (first.cpuTrace?.length || (first.cpuTime ?? first.t) < start)) {
    // Do not feed pre-window samples to other charts. Only the CPU curve
    // needs a left endpoint to recover real knots within the first interval.
    // A clipped gap has no sensor anchor unless both readings use the same epoch.
    const prior = previous && first.t - previous.t <= 15000 &&
      (previous.cpuPowerW != null || previous.cpuOffset === first.cpuOffset)
      ? { at: previous.cpuPowerW == null ? previous.t : previous.cpuTime ?? previous.t,
          watts: previous.cpuPowerW ?? null }
      : undefined;
    rows[0] = { ...first, cpuWindow: { start, prior } };
  }
  return rows;
}

function firstIndex(samples: readonly MonitorSample[], start: number, strictlyAfter = false) {
  let lo = 0, hi = samples.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (strictlyAfter ? samples[mid].t <= start : samples[mid].t < start) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function isPollingGap(
  waitedMs: number,
  intervalMs: number,
  previousIntervalMs: number,
): boolean {
  return waitedMs > 3 * Math.max(intervalMs, previousIntervalMs);
}

// Arrays are immutable once published. Reuse an index across all charts in a row.
const gpuIndices = new WeakMap<readonly GpuSample[], Map<string, GpuSample>>();
export function sampleGpu(row: MonitorSample, key: string) {
  const devices = row.gpus;
  // Ordinals normally match array slots. Index only sparse/reordered lists.
  const direct = devices[Number(key)];
  if (direct?.key === key) return direct;
  if (devices.length <= 1) return devices[0]?.key === key ? devices[0] : undefined;
  let index = gpuIndices.get(devices);
  if (!index) {
    index = new Map(devices.map(device => [device.key, device]));
    gpuIndices.set(devices, index);
  }
  return index.get(key);
}

// Merge aliases within each poll before taking peaks across polls.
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

// The maximum of a sum is not the sum of each model's independent peaks.
function addModelPeaks(
  peaks: Map<string, ModelRates>,
  rates: ReadonlyMap<string, ModelRates>,
) {
  for (const [model, rate] of rates) {
    const prior = peaks.get(model);
    peaks.set(model, {
      unavailable: rate.unavailable && (!prior || prior.unavailable),
      decode: Math.max(prior?.decode ?? 0, rate.unavailable ? 0 : rate.decode),
      prefill: Math.max(prior?.prefill ?? 0, rate.prefill),
    });
  }
}

/** Keep sensor extrema at their own timestamps, then aggregate token rates between them. */
export function thinSamples(
  samples: readonly MonitorSample[],
  limit: number,
  api: ApiMonitorResponse | null = null,
): MonitorSample[] {
  if (limit <= 0) return [];
  const aliases = modelAliases(api);
  if (samples.length <= limit) {
    return aliases.size ? samples.map((row) => resolveSample(row, aliases)) : [...samples];
  }
  const metrics = ["cpuPowerW", "cpuTempC", "cpu", "ramUsedGb"];
  const devices = new Map<string, number>();
  const ordered: string[] = [];
  for (const sample of samples) {
    for (let j = 0; j < sample.gpus.length; j++) {
      const key = sample.gpus[j].key;
      if (key !== ordered[j] && !devices.has(key)) {
        ordered.push(key);
        devices.set(key, metrics.length);
        metrics.push("powerW:" + key, "temperatureC:" + key, "load:" + key, "vramUsedGb:" + key);
      }
    }
  }
  const capacity = 1 + metrics.length * 2;
  const groups = Math.max(1, Math.floor((limit - 2) / capacity));
  const size = Math.ceil(samples.length / groups);
  const result: MonitorSample[] = [];
  const last = metrics.map(() => -1);
  const low = new Float64Array(metrics.length), high = low.slice();
  const min = new Int32Array(metrics.length), max = min.slice();
  const gaps: { at: number; name: string }[] = [];
  function track(id: number, value: number | null | undefined, i: number) {
    if (value == null || !Number.isFinite(value)) return;
    if (last[id] >= 0 && last[id] < i - 1) gaps.push({ at: i, name: metrics[id] });
    last[id] = i;
    if (value < low[id]) { low[id] = value; min[id] = i; }
    if (value > high[id]) { high[id] = value; max[id] = i; }
  }
  const selected = new Uint8Array(samples.length);
  let remaining = limit;
  function keep(i: number) {
    if (remaining && !selected[i]) {
      selected[i] = 1;
      remaining--;
    }
  }
  keep(samples.length - 1);
  // End the previous bucket before the latest interval. Its peak must
  // never replace the actual current rate, including a measured zero.
  if (limit > 1) keep(samples.length - 2);
  for (let offset = 0; offset < samples.length; offset += size) {
    const end = Math.min(offset + size, samples.length);
    low.fill(Infinity);
    high.fill(-Infinity);
    for (let i = offset; i < end; i++) {
      const row = samples[i];
      track(0, row.cpuPowerW, i);
      track(1, row.cpuTempC, i);
      track(2, row.cpu, i);
      track(3, row.ramUsedGb, i);
      for (let j = 0; j < row.gpus.length; j++) {
        const gpu = row.gpus[j];
        const id = ordered[j] === gpu.key ? 4 + 4*j : devices.get(gpu.key)!;
        track(id, gpu.powerW, i);
        track(id + 1, gpu.temperatureC, i);
        track(id + 2, gpu.load, i);
        track(id + 3, gpu.vramUsedGb, i);
      }
    }
    keep(end - 1);
    for (let id = 0; id < metrics.length; id++) {
      if (low[id] !== Infinity) { keep(max[id]); keep(min[id]); }
    }
  }
  // Coincident extrema should not leave large blank stretches in flat series.
  const available = samples.length - limit + remaining;
  let credit = 0;
  let decode: number | null = null, prefill: number | null = null, pause = false, pollingGap = false;
  let peaks: Map<string, ModelRates> | undefined;
  let onlyTotal = true;
  let gap = 0;
  for (let i = 0; i < samples.length; i++) {
    const row = aliases.size ? resolveSample(samples[i], aliases) : samples[i];
    onlyTotal &&= !!row.onlyTotal;
    if (row.gap) pollingGap = true;
    if (row.breakBefore || row.gap || (i && !row.recorded && row.t - samples[i-1].t > 15000)) pause = true;
    if (row.decode != null && (decode == null || row.decode > decode)) decode = row.decode;
    if (row.prefill != null && (prefill == null || row.prefill > prefill)) prefill = row.prefill;
    let emit = !!selected[i];
    if (!emit) {
      credit += remaining;
      if (credit >= available) {
        credit -= available;
        emit = true;
      }
    }
    if (row.byModel?.size && (!emit || peaks)) {
      addModelPeaks(peaks ??= new Map(), row.byModel);
    }
    if (!emit) continue;
    let seriesBreaks: string[] | undefined;
    while (gap < gaps.length && gaps[gap].at <= i) {
      const name = gaps[gap++].name;
      if (!seriesBreaks?.includes(name)) (seriesBreaks ??= []).push(name);
    }
    result.push(!pause && !seriesBreaks && !peaks && !!row.onlyTotal === onlyTotal && row.decode === decode && row.prefill === prefill
      ? row : {
        ...row, breakBefore: pause, ...(pollingGap ? { gap: true } : {}),
        onlyTotal: onlyTotal || undefined,
        decode, prefill, byModel: peaks ?? row.byModel, seriesBreaks,
      });
    peaks = undefined;
    onlyTotal = true;
    pause = pollingGap = false;
    decode = prefill = null;
  }
  return result;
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

/** One interval for all slots. A finished request swaps its live count for final usage, even when its slot is reused. */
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
      // Older servers: running estimates only. Never add terminal rates.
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
    // Idle models drop out of the window; keep their measured zero even if another model is unavailable.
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
    const model = entry.server_model ?? aliases.get(entry.model);
    return model && isRequest(entry) ? { ...entry, model } : entry;
  });
}

// Split only a weight-format suffix; colons also appear in registry addresses and aliases.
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

export function chartModelNames(
  api: ApiMonitorResponse | null,
  samples: readonly MonitorSample[],
): string[] {
  const names = new Set<string>();
  for (const row of api ? monitorEntries(api) : []) {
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
  if (sample.onlyTotal) return null;
  const rates = sample.byModel?.get(model);
  if (metric === "decode" && rates?.unavailable) return null;
  return rates?.[metric] ?? (sample[metric] == null ? null : 0);
}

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

/** Names behind the popup's total rate: a connected model can answer beside an idle local one. */
export function popupNames(
  now: ModelNow,
  sample: MonitorSample | undefined,
): string[] {
  const idle = now.phase.kind === "ready" && now.others.length === 0;
  const names = [...(idle ? (sample?.byModel ?? []) : [])]
    .filter(([, rates]) => rates.decode > 0)
    .map(([model]) => shortName(model));
  return names.length > 0 ? names : [now.name];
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
        ? (entry.live_completion_tokens ?? entry.completion_tokens ?? 0)
        : (entry.completion_tokens ?? 0),
    };
  }
  return null;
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
  outputRate: number | null;
  promptRate: number | null;
  reusedTokens: number;
  reusedRequests: number;
}

/** Connected models and Transformers report a rate without an engine decode span. */
function withReportedDecode(entry: ApiMonitorEntry): ApiMonitorEntry {
  const tokens = entry.completion_tokens ?? 0;
  const rate = entry.tok_per_sec ?? 0;
  return entry.decode_ms == null && tokens > 1 && rate > 0
    ? { ...entry, decode_ms: ((tokens - 1) / rate) * 1000 }
    : entry;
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
    outputRate:
      computeStats(requests).tokensPerSecond ??
      computeStats(requests.map(withReportedDecode)).tokensPerSecond,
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
  // Same identifiers as the picker, so a bare GGUF request doesn't add a second server row.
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

/** Integrate raw observations before chart downsampling. */
export function windowCpuWh(samples: readonly MonitorSample[]): number | null {
  return windowEnergy(samples, -Infinity).cpuWh;
}

/** Integrate each sensor on its own time axis, clipping the first trapezoid. */
export function windowEnergy(raw: readonly MonitorSample[], start: number) {
  let cpuWh: number | null = null;
  const energyTotals: Record<string, number> = {};
  let estimatedGpus: Set<string> | undefined;
  const end = raw.at(-1)?.t ?? start;
  // Keep the leading trapezoid, including any repeated sensor readings.
  const first = Math.max(0, firstIndex(raw, start - 15000) - 1);
  let prior = raw[first];
  // Use one display offset per uninterrupted run, even for an old window
  // boundary. A pause or a clock jump starts a new independent epoch.
  let runEnd = first;
  let gpuOffset: number | undefined;
  let gpuFloor = prior?.breakBefore ? Math.max(start, prior.t) : start;
  let floor = prior?.breakBefore ? Math.max(start, prior.t) : start;

  for (let i = first + 1; i < raw.length; i++) {
    const a = raw[i - 1], b = raw[i];
    // Recorded means and peaks support the charts but must never add Wh
    // or bridge a period during which live monitoring was suspended.
    if (a.recorded || b.recorded || b.breakBefore || b.t <= a.t || b.t - a.t > 15000) {
      prior = b;
      gpuFloor = floor = Math.max(start, b.t);
      continue;
    }
    const at = b.cpuTime ?? b.t, pt = prior.cpuTime ?? prior.t;
    if (b.cpuPowerW == null || prior.cpuPowerW == null) {
      if (prior.cpuPowerW == null && b.cpuTrace?.length) {
        // Only integrate adjacent measured points after the failed poll.
        const curve = recoveredPackage(b, prior.t, b.cpuPowerW == null ? b.t : at);
        for (let k = 1; k < curve.length; k++) {
          const x = curve[k-1], y = curve[k];
          if (y.at - x.at > 3000) continue;
          const wh = clippedWh(x.at,y.at,x.watts,y.watts,floor,end);
          if (wh != null) cpuWh = (cpuWh ?? 0) + wh * timeScale(prior,b);
        }
      } else if (prior.cpuPowerW != null && b.cpuTrace?.length && at > pt && at - pt <= 15000) {
        const points = packagePoints({at:pt, watts:prior.cpuPowerW}, {at, watts:null},
          b.cpuTrace, b.cpuOffset);
        const left = Math.max(pt, floor), right = Math.min(points[points.length - 2].at, end);
        const wh = left < right ? integral(points, left, right) : null;
        if (wh != null) cpuWh = (cpuWh ?? 0) + wh * timeScale(prior,b);
      }
      floor = Math.max(floor, b.cpuPowerW == null || at <= prior.t ? b.t : at);
      prior = b;
    } else if (at > pt) {
      const wh = b.cpuTrace?.length && at - pt <= 15000
        ? integral(packagePoints({at:pt, watts:prior.cpuPowerW}, {at, watts:b.cpuPowerW},
            b.cpuTrace, b.cpuOffset), Math.max(pt,floor), Math.min(at,end))
        : clippedWh(pt, at, prior.cpuPowerW, b.cpuPowerW, floor, end);
      if (wh != null && at > floor && end > pt) cpuWh = (cpuWh ?? 0) + wh * timeScale(prior,b);
      prior = b;
    }
    // A translated knot can be inside the window even when the response
    // itself predates the cut. Only skip it on a purely local clock.
    if (!b.gpus.length || (b.t <= start && b.gpuStamp == null)) continue;
    if (i > runEnd && b.gpuStamp != null) {
      runEnd = i;
      while (runEnd + 1 < raw.length && !raw[runEnd + 1].recorded && !raw[runEnd + 1].breakBefore &&
        raw[runEnd + 1].t > raw[runEnd].t && raw[runEnd + 1].t - raw[runEnd].t <= 15000) runEnd++;
      gpuOffset = raw[runEnd].gpuOffset;
    }
    const scale = timeScale(a,b);
    // All cards in one inventory have the same timestamp.
    const hardware = a.gpuStamp != null && b.gpuStamp != null && gpuOffset != null;
    const left = hardware ? a.gpuStamp! + gpuOffset! : a.gpuTime ?? a.t;
    const right = hardware ? b.gpuStamp! + gpuOffset! : b.gpuTime ?? b.t;
    const cached = b.gpuEnergy?.previous === a.t ? b.gpuEnergy : undefined;
    const shift = cached?.serverTime ? gpuOffset ?? b.gpuOffset ?? 0 : 0;
    const lo = gpuFloor - shift, hi = end - shift;
    let index: Map<string, number | null> | undefined;
    for (let j = 0; j < b.gpus.length; j++) {
      const gpu = b.gpus[j], same = a.gpus[j]?.key === gpu.key;
      if (!same && !index) index = new Map(a.gpus.map(g => [g.key, g.powerW]));
      const watts = same ? a.gpus[j].powerW : index?.get(gpu.key);
      const segment = cached?.key === gpu.key ? cached : undefined;
      const wh = segment
        ? lo >= segment.through || hi <= segment.from || segment.through <= segment.from ? null
          : lo <= segment.from && hi >= segment.through ? segment.wh
          : integral(unpack(segment.points), Math.max(lo, segment.from), Math.min(hi, segment.through))
        : clippedWh(left, right, watts, gpu.powerW, gpuFloor, end);
      if (wh != null) {
        energyTotals[gpu.key] = (energyTotals[gpu.key] ?? 0) + wh * scale;
        if (segment?.estimatedUntil != null && lo < segment.estimatedUntil)
          (estimatedGpus ??= new Set()).add(gpu.key);
      }
    }
  }
  return estimatedGpus ? { cpuWh, energyTotals, estimatedGpus } : { cpuWh, energyTotals };
}
