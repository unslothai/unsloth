// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GpuDevice } from "../hooks/use-system.ts";

export const MONITOR_DETAIL_METRICS = [
  "gpuLoad",
  "temperature",
  "power",
] as const;

export type MonitorDetailMetric = (typeof MONITOR_DETAIL_METRICS)[number];

/** An empty list is a choice; anything else with no known metric (older state, hand edits) means all. */
export function selectedDetailMetrics(
  stored: unknown,
): ReadonlySet<MonitorDetailMetric> {
  const known = Array.isArray(stored)
    ? MONITOR_DETAIL_METRICS.filter((metric) => stored.includes(metric))
    : [];
  return new Set(
    known.length > 0 || (Array.isArray(stored) && stored.length === 0)
      ? known
      : MONITOR_DETAIL_METRICS,
  );
}

export interface GpuTelemetryRow {
  key: string;
  name: string;
  loadPct: number | null;
  temperatureC: number | null;
  powerDrawW: number | null;
  powerLimitW: number | null;
  powerPct: number | null;
}

function finite(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function telemetryRow(
  device: GpuDevice,
  position: number,
  count: number,
  metrics: ReadonlySet<MonitorDetailMetric>,
): GpuTelemetryRow | null {
  const ordinal = device.visible_ordinal ?? device.index ?? position;
  const loadPct = metrics.has("gpuLoad")
    ? finite(device.gpu_utilization_pct)
    : null;
  const temperatureC = metrics.has("temperature")
    ? finite(device.temperature_c)
    : null;
  const powerDrawW = metrics.has("power") ? finite(device.power_draw_w) : null;
  const powerLimitW = powerDrawW !== null ? finite(device.power_limit_w) : null;
  if (loadPct === null && temperatureC === null && powerDrawW === null) {
    return null;
  }
  return {
    key: `${ordinal}`,
    name:
      count > 1
        ? `GPU ${ordinal}${device.name ? `: ${device.name}` : ""}`
        : (device.name ?? `GPU ${ordinal}`),
    loadPct,
    temperatureC,
    powerDrawW,
    powerLimitW,
    powerPct:
      powerDrawW !== null && powerLimitW !== null && powerLimitW > 0
        ? (powerDrawW / powerLimitW) * 100
        : null,
  };
}

/** One row per device that reported at least one selected reading; nothing is fabricated. */
export function gpuTelemetryRows(
  devices: readonly GpuDevice[],
  metrics: ReadonlySet<MonitorDetailMetric>,
): GpuTelemetryRow[] {
  return [...gpuTelemetryByDevice(devices, metrics).values()];
}

/** Keyed by the device object, so a filtered card list finds its own row and never a neighbour's. */
export function gpuTelemetryByDevice(
  devices: readonly GpuDevice[],
  metrics: ReadonlySet<MonitorDetailMetric>,
): Map<GpuDevice, GpuTelemetryRow> {
  const rows = new Map<GpuDevice, GpuTelemetryRow>();
  devices.forEach((device, position) => {
    const row = telemetryRow(device, position, devices.length, metrics);
    if (row) rows.set(device, row);
  });
  return rows;
}

export type UsageLevel = "ok" | "warm" | "hot";

/** For a pool that can run out (RAM, VRAM). Load and power are not capacity and take no level. */
export function usageLevel(percent: number): UsageLevel {
  if (percent >= 90) {
    return "hot";
  }
  if (percent >= 70) {
    return "warm";
  }
  return "ok";
}

function gibFigure(value: number): string {
  return value.toFixed(value >= 10 ? 1 : 2);
}

export function formatGiB(value: number): string {
  // Backend reports binary units (bytes / 1024**3), so label GiB.
  return `${gibFigure(value)} GiB`;
}

/** "11.2 / 12.0 GiB". A null reading is unknown, not zero. */
export function formatGiBUsage(usedGb: number | null, totalGb: number): string {
  return `${usedGb === null ? "--" : gibFigure(usedGb)} / ${formatGiB(totalGb)}`;
}

// Most hosts keep a few stale pages swapped out; that is not memory pressure worth a row.
const SWAP_ROW_MIN_GB = 0.1;

/** null hides the row: no reading (older backend, unreadable) or next to nothing swapped. */
export function swapUsage(
  usedGb: number | null | undefined,
  totalGb: number | null | undefined,
): { usedGb: number; totalGb: number; percent: number } | null {
  if (typeof usedGb !== "number" || !Number.isFinite(usedGb) || usedGb < SWAP_ROW_MIN_GB) {
    return null;
  }
  // macOS grows its swap file on demand, so a total can trail the usage it was read beside.
  const total =
    typeof totalGb === "number" && Number.isFinite(totalGb) && totalGb > usedGb
      ? totalGb
      : usedGb;
  return { usedGb, totalGb: total, percent: (usedGb / total) * 100 };
}

/** Most cards throttle in the high 80s, so the bar warns before that. */
export function temperatureLevel(celsius: number): UsageLevel {
  if (celsius >= 90) {
    return "hot";
  }
  if (celsius >= 80) {
    return "warm";
  }
  return "ok";
}

export function formatTemperature(celsius: number): string {
  return `${Math.round(celsius)}°C`;
}

// An idle Apple GPU really draws under 1 W; "0 W" reads as a broken sensor, so keep a decimal there.
function watts(value: number): string {
  return value < 10 ? value.toFixed(1) : String(Math.round(value));
}

export function formatPower(drawW: number, limitW: number | null): string {
  return limitW !== null && limitW > 0
    ? `${watts(drawW)} / ${Math.round(limitW)} W`
    : `${watts(drawW)} W`;
}
