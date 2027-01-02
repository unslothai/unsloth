// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MonitorGpu } from "../../components/monitor-cards.ts";
import type { SystemInfoResponse } from "../../hooks/use-system.ts";
import type { MonitorSample } from "./live-history.ts";

type GpuValues = Record<"load" | "vram" | "temp" | "power", number | null>;

export interface RecordedSample {
  t: number;
  cpu: number | null;
  cpu_temp: number | null;
  cpu_power?: number | null;
  ram: number | null;
  decode: number | null;
  disk_read: number | null;
  disk_write: number | null;
  net_recv: number | null;
  net_sent: number | null;
  peak: { cpu: number | null; cpu_power?: number | null; ram: number | null };
  gpus: (GpuValues & { key: string; peak: GpuValues })[];
}

export interface RecordedHistory {
  now?: number;
  bucket_s: number;
  samples: RecordedSample[];
}

export function recordedGpuKey(
  system: Pick<SystemInfoResponse, "gpu"> | null,
  gpu: MonitorGpu,
): string {
  const source = !gpu.ggufOnly && system?.gpu?.available ? "gpu" : "inference";
  const { index_kind: kind, index, name } = gpu.device;
  return [source, kind ?? "", index ?? 0, name ?? ""].join(":");
}

const RECORD_STEP_S = 10;
const CLOCK_SLACK_S = 5;
export const HISTORY_REFRESH_MS = 60_000;

export function onBrowserClock(
  history: RecordedHistory,
  browserMs: number,
  pausedAt?: number,
): RecordedHistory {
  const ahead = history.now === undefined ? 0 : browserMs / 1000 - history.now;
  const shift = Math.abs(ahead) <= CLOCK_SLACK_S ? 0 : ahead;
  const samples = shift
    ? history.samples.map((row) => ({ ...row, t: row.t + shift }))
    : history.samples;
  // Only a new fetch on pause can include later readings in the same mean.
  // Buckets are labelled by their start and cannot be split in the browser.
  if (pausedAt !== undefined && history.bucket_s > RECORD_STEP_S) {
    return {
      ...history,
      samples: samples.filter((row) => (row.t + history.bucket_s) * 1000 <= pausedAt),
    };
  }
  return shift ? { ...history, samples } : history;
}

export function recordedSamples(
  history: RecordedHistory,
  liveKeys: ReadonlyMap<string, string>,
): MonitorSample[] {
  const averaged = history.bucket_s > RECORD_STEP_S;
  const longestStep = (averaged ? 1.5 : 3) * history.bucket_s;
  return history.samples.map((sample, index) => ({
    t: sample.t * 1000,
    recorded: true,
    ...(index > 0 && sample.t - history.samples[index - 1].t > longestStep
      ? { gap: true }
      : {}),
    cpu: sample.cpu,
    cpuTempC: sample.cpu_temp,
    cpuPowerW: sample.cpu_power ?? null,
    ramUsedGb: sample.ram,
    gpus: sample.gpus.map((gpu) => ({
      key: liveKeys.get(gpu.key) ?? gpu.key,
      load: gpu.load,
      vramUsedGb: gpu.vram,
      temperatureC: gpu.temp,
      powerW: gpu.power,
      ...(averaged
        ? {
            peak: {
              load: gpu.peak.load,
              vramUsedGb: gpu.peak.vram,
              temperatureC: gpu.peak.temp,
              powerW: gpu.peak.power,
            },
          }
        : {}),
    })),
    decode: sample.decode,
    onlyTotal: true,
    prefill: null,
    diskRead: sample.disk_read,
    diskWrite: sample.disk_write,
    netRecv: sample.net_recv,
    netSent: sample.net_sent,
    ...(averaged
      ? {
          peak: {
            cpu: sample.peak.cpu,
            ramUsedGb: sample.peak.ram,
            ...(sample.peak.cpu_power != null ? { cpuPowerW: sample.peak.cpu_power } : {}),
          },
        }
      : {}),
  }));
}

export function fillGaps(
  live: readonly MonitorSample[],
  recorded: readonly MonitorSample[],
): MonitorSample[] {
  const near = 1.5 * RECORD_STEP_S * 1000;
  let next = 0;
  const missing: MonitorSample[] = [];
  for (const sample of recorded) {
    while (next < live.length && live[next].t < sample.t - near) {
      next += 1;
    }
    if (next >= live.length || live[next].t > sample.t + near) {
      missing.push(sample.recorded ? sample : { ...sample, recorded: true });
    }
  }
  if (missing.length === 0) {
    return [...live];
  }
  return [...live, ...missing]
    .sort((a, b) => a.t - b.t)
    .map((sample, index, all) => {
      const gap =
        index > 0 && sample.t - all[index - 1].t > 3 * RECORD_STEP_S * 1000;
      if (index > 0 && sample.recorded !== all[index - 1].recorded) {
        return { ...sample, gap, breakBefore: true };
      }
      if (!sample.recorded) return sample;
      return gap === (sample.gap ?? false) ? sample : { ...sample, gap };
    });
}

export function endNow(
  recorded: readonly MonitorSample[],
  live: MonitorSample | undefined,
  bucketMs: number,
): MonitorSample[] {
  const last = recorded[recorded.length - 1];
  if (!live || (last && live.t <= last.t)) {
    return [...recorded];
  }
  const gap =
    last !== undefined && live.t - last.t > 2 * bucketMs + HISTORY_REFRESH_MS;
  return [...recorded, gap ? { ...live, gap } : { ...live, gap: false }];
}
