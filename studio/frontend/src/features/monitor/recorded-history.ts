// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Must run under node --test, which cannot resolve the "@/" alias.

import type { MonitorGpu } from "../../components/monitor-cards.ts";
import type { SystemInfoResponse } from "../../hooks/use-system.ts";
import type { MonitorSample } from "./live-history.ts";

type GpuValues = Record<"load" | "vram" | "temp" | "power", number | null>;

export interface RecordedSample {
  /** Epoch seconds. */
  t: number;
  cpu: number | null;
  cpu_temp: number | null;
  ram: number | null;
  decode: number | null;
  prefill: number | null;
  disk_read: number | null;
  disk_write: number | null;
  net_recv: number | null;
  net_sent: number | null;
  peak: { cpu: number | null; ram: number | null };
  gpus: (GpuValues & { key: string; peak: GpuValues })[];
}

export interface RecordedHistory {
  bucket_s: number;
  samples: RecordedSample[];
}

/** The recorder's name for this card (monitor_history.py). */
export function recordedGpuKey(
  system: Pick<SystemInfoResponse, "gpu"> | null,
  gpu: MonitorGpu,
): string {
  const source = !gpu.ggufOnly && system?.gpu?.available ? "gpu" : "inference";
  const { index_kind: kind, index, name } = gpu.device;
  return [source, kind ?? "", index ?? 0, name ?? ""].join(":");
}

const RECORD_STEP_S = 10;

export function recordedSamples(
  history: RecordedHistory,
  liveKeys: ReadonlyMap<string, string>,
): MonitorSample[] {
  const averaged = history.bucket_s > RECORD_STEP_S;
  return history.samples.map((sample, index) => ({
    t: sample.t * 1000,
    ...(index > 0 &&
    sample.t - history.samples[index - 1].t > 3 * history.bucket_s
      ? { gap: true }
      : {}),
    cpu: sample.cpu,
    cpuTempC: sample.cpu_temp,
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
    prefill: sample.prefill,
    diskRead: sample.disk_read,
    diskWrite: sample.disk_write,
    netRecv: sample.net_recv,
    netSent: sample.net_sent,
    ...(averaged
      ? { peak: { cpu: sample.peak.cpu, ramUsedGb: sample.peak.ram } }
      : {}),
  }));
}

/** Live samples win; recorded ones fill the stretches when no monitor was open. */
export function fillGaps(
  live: readonly MonitorSample[],
  recorded: readonly MonitorSample[],
): MonitorSample[] {
  const near = 1.5 * RECORD_STEP_S * 1000;
  let next = 0;
  const missing = recorded.filter((sample) => {
    while (next < live.length && live[next].t < sample.t - near) {
      next += 1;
    }
    return next >= live.length || live[next].t > sample.t + near;
  });
  if (missing.length === 0) {
    return [...live];
  }
  return [...live, ...missing]
    .sort((a, b) => a.t - b.t)
    .map((sample, index, all) => {
      const joined =
        index > 0 && sample.t - all[index - 1].t <= 3 * RECORD_STEP_S * 1000;
      return sample.gap && joined ? { ...sample, gap: false } : sample;
    });
}

/** Ends at the live reading, so a chart of old history still runs up to now. */
export function endNow(
  recorded: readonly MonitorSample[],
  live: MonitorSample | undefined,
  bucketMs: number,
): MonitorSample[] {
  const last = recorded[recorded.length - 1];
  if (!live || (last && live.t <= last.t)) {
    return [...recorded];
  }
  const gap = last !== undefined && live.t - last.t > 3 * bucketMs;
  return [...recorded, gap ? { ...live, gap } : { ...live, gap: false }];
}
