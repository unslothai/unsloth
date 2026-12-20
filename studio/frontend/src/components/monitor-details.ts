// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GpuDevice } from "../hooks/use-system.ts";
import {
  getTemperatureUnit,
  type TemperatureUnit,
} from "../lib/temperature-unit.ts";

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

export function cpuPower(
  value: number | null | undefined,
  enabled: boolean,
  metrics: ReadonlySet<MonitorDetailMetric>,
): number | null {
  const watts = finite(value);
  return enabled && metrics.has("power") && watts !== null && watts >= 0 ? watts : null;
}

export function packageReading(
  draw: number,
  pptW?: number | null,
  tdpW?: number | null,
  pbpW?: number | null,
) {
  const ppt = finite(pptW);
  const tdp = finite(tdpW ?? pbpW);
  const hasPpt = ppt !== null && ppt > 0;
  const hasTdp = tdp !== null && tdp > 0;
  // The fallback gives boost headroom. It is not a measured power limit.
  const scale = hasPpt ? ppt : hasTdp ? tdp * 1.5 : null;
  const parts = [formatPower(draw, null)];
  if (hasPpt) parts.push(`PPT ${watts(ppt)} W`);
  if (hasTdp) parts.push(`${tdpW == null ? "PBP" : "TDP"} ${watts(tdp)} W`);
  return {
    text: parts.join(" / "),
    scale,
    percent: scale === null ? null : Math.min(100, (draw / scale) * 100),
    marker: scale !== null && hasTdp && tdp <= scale ? (tdp / scale) * 100 : null,
    ppt: hasPpt ? ppt : null,
    tdp: hasTdp ? tdp : null,
  };
}

export function cpuTemperature(
  value: number | null | undefined,
  enabled: boolean,
  metrics: ReadonlySet<MonitorDetailMetric>,
): number | null {
  return enabled && metrics.has("temperature") ? finite(value) : null;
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

export function formatGiBUsage(usedGb: number | null, totalGb: number): string {
  return `${usedGb === null ? "--" : gibFigure(usedGb)} / ${formatGiB(totalGb)}`;
}

const SWAP_ROW_MIN_GB = 0.1;

export function swapUsage(
  usedGb: number | null | undefined,
  totalGb: number | null | undefined,
): { usedGb: number; totalGb: number; percent: number } | null {
  if (typeof usedGb !== "number" || !Number.isFinite(usedGb) || usedGb < SWAP_ROW_MIN_GB) {
    return null;
  }
  // macOS grows its swap file on demand, so a total can trail the usage.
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

export function temperatureValue(
  celsius: number,
  unit: TemperatureUnit = getTemperatureUnit(),
): number {
  return Math.round(unit === "F" ? (celsius * 9) / 5 + 32 : celsius);
}

export function temperatureSuffix(
  unit: TemperatureUnit = getTemperatureUnit(),
): string {
  return unit === "F" ? "°F" : "°C";
}

export function formatTemperature(
  celsius: number,
  unit: TemperatureUnit = getTemperatureUnit(),
): string {
  return `${temperatureValue(celsius, unit)}${temperatureSuffix(unit)}`;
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
