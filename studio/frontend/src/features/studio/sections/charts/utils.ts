// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LossHistoryItem, OutlierMode, SmoothedLossItem } from "./types";

export const CHART_SYNC_ID = "train-metrics-sync";
export const MAX_RENDER_POINTS = 800;
export const CHART_CONTAINER_CLASS = "h-[calc(220px*var(--ui-space-scale,1))] 4xl:h-[calc(300px*var(--ui-space-scale,1))] w-full";
export const DEFAULT_CHART_MARGIN = { top: 4, right: 8, bottom: 0, left: 4 };
export const DEFAULT_Y_AXIS_WIDTH = "auto";
const TRAILING_ZEROES_RE = /\.?0+$/;
const NEGATIVE_ZERO_RE = /^-0$/;

// Only strip trailing zeros after a decimal point, or "25000" becomes "25".
function trimFormatted(text: string): string {
  const trimmed = text.includes(".")
    ? text.replace(TRAILING_ZEROES_RE, "")
    : text;
  return trimmed.replace(NEGATIVE_ZERO_RE, "0");
}

export const placeholderEvalData = [
  { step: 0, loss: 2.8 },
  { step: 50, loss: 2.4 },
  { step: 100, loss: 2.0 },
  { step: 150, loss: 1.7 },
  { step: 200, loss: 1.5 },
];

export function toLog1p(value: number): number {
  const safe = Number.isFinite(value) ? Math.max(value, 0) : 0;
  return Math.log10(safe + 1);
}

export function fromLog1p(value: number): number {
  return Math.max(0, 10 ** value - 1);
}

export function formatMetric(value: number): string {
  if (!Number.isFinite(value)) {
    return "0";
  }
  const abs = Math.abs(value);
  let decimals = 6;

  if (abs >= 1000) {
    decimals = 0;
  } else if (abs >= 100) {
    decimals = 2;
  } else if (abs >= 1) {
    decimals = 4;
  } else if (abs >= 0.01) {
    decimals = 5;
  } else if (abs >= 0.0001) {
    decimals = 6;
  } else {
    decimals = 8;
  }

  return trimFormatted(value.toFixed(decimals));
}

// New TRL logs rewards/<fn>/mean; older TRL (and the notebook tables) log rewards/<fn>.
export const REWARD_LOG_KEY = /^rewards\/(.+?)(\/mean)?$/;

/** The reward's own id: its TRL function name swaps the id's hyphens for underscores. */
export function rewardLogLabel(key: string): string {
  return key.replace(REWARD_LOG_KEY, "$1").replace(/_/g, "-");
}

/** A loss readout: GRPO losses sit near 1e-5, which four fixed decimals show as 0.0000. */
export function formatLoss(value: number): string {
  const abs = Math.abs(value);
  return abs > 0 && abs < 0.001 ? value.toExponential(2) : value.toFixed(4);
}

export function formatAxisMetric(value: number): string {
  if (!Number.isFinite(value)) {
    return "0";
  }

  const abs = Math.abs(value);
  if (abs > 0 && abs < 0.001) {
    // GRPO losses sit near 1e-5: fixed decimals would label every tick 0.
    const [mantissa, exponent] = value.toExponential(2).split("e");
    return `${trimFormatted(mantissa)}e${exponent}`;
  }
  let decimals = 4;

  if (abs >= 1000) {
    decimals = 0;
  } else if (abs >= 100) {
    decimals = 1;
  } else if (abs >= 1) {
    decimals = 3;
  } else if (abs >= 0.01) {
    decimals = 4;
  } else {
    decimals = 5;
  }

  return trimFormatted(value.toFixed(decimals));
}

export function formatStepTick(value: number): string {
  if (value >= 1_000_000) {
    return `${(value / 1_000_000).toFixed(1)}M`;
  }
  if (value >= 1_000) {
    return `${(value / 1_000).toFixed(1)}k`;
  }
  return String(Math.round(value));
}

export function compressSeries<T>(data: T[], maxPoints: number): T[] {
  if (data.length <= maxPoints) {
    return data;
  }

  const stride = Math.ceil(data.length / maxPoints);
  return data.filter(
    (_item, index) => index % stride === 0 || index === data.length - 1,
  );
}

/** `rows`, or past MAX_RENDER_POINTS the lowest and highest value of each stretch, so no peak is lost. */
function keepExtremes(
  rows: Record<string, number>[],
  key: string,
): Record<string, number>[] {
  if (rows.length <= MAX_RENDER_POINTS) {
    return rows;
  }
  const kept = [rows[0], rows[rows.length - 1]];
  const size = Math.ceil(rows.length / (MAX_RENDER_POINTS / 4));
  for (let from = 0; from < rows.length; from += size) {
    let low = rows[from];
    let high = low;
    for (const row of rows.slice(from, from + size)) {
      if (row[key] < low[key]) low = row;
      if (row[key] > high[key]) high = row;
    }
    kept.push(low, high);
  }
  return kept;
}

/**
 * The rows an RL chart draws: the steps the loss charts keep (their synced tooltips look a step up by value), and in
 * the visible window, up to the point past each edge, every value of a short line and every peak of a long one.
 */
export function compressRlRows(
  rows: Record<string, number>[],
  [start, end]: [number, number],
): Record<string, number>[] {
  if (rows.length <= MAX_RENDER_POINTS) {
    return rows;
  }

  const lines = new Map<string, Record<string, number>[]>();
  for (const row of rows) {
    for (const key in row) {
      if (key === "step") continue;
      const line = lines.get(key);
      if (line) line.push(row);
      else lines.set(key, [row]);
    }
  }
  const kept = new Set(compressSeries(rows, MAX_RENDER_POINTS));
  for (const [key, line] of lines) {
    const first = line.findIndex((row) => row.step >= start);
    if (first < 0) continue;
    const past = line.findIndex((row) => row.step > end);
    const shown = line.slice(
      Math.max(0, first - 1),
      past < 0 ? line.length : past + 1,
    );
    for (const row of keepExtremes(shown, key)) kept.add(row);
  }
  return rows.filter((row) => kept.has(row));
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function buildStepTicks(
  min: number,
  max: number,
  targetCount = 6,
): number[] {
  if (!(Number.isFinite(min) && Number.isFinite(max))) {
    return [0, 1];
  }
  if (max <= min) {
    return [min, max];
  }

  const stepSize = Math.max(1, Math.ceil((max - min) / (targetCount - 1)));
  const ticks: number[] = [];
  let current = min;

  while (current < max) {
    ticks.push(current);
    current += stepSize;
  }

  ticks.push(max);
  return Array.from(new Set(ticks));
}

/** floor: a bound the series never crosses (a learning rate is never negative), so the padding stops there. */
export function buildYDomain(
  values: number[],
  floor?: number,
): [number, number] {
  const finiteValues = values.filter((value) => Number.isFinite(value));
  if (finiteValues.length === 0) {
    return [floor ?? 0, (floor ?? 0) + 1];
  }

  // Not Math.min(...finiteValues): a long run has more values than a call takes.
  const min = finiteValues.reduce((low, value) => Math.min(low, value));
  const max = finiteValues.reduce((high, value) => Math.max(high, value));
  const atFloor = (low: number): number =>
    floor !== undefined && min >= floor ? Math.max(floor, low) : low;

  if (min === max) {
    const base = Math.abs(min);
    const pad = base > 0 ? base * 0.08 : 0.1;
    return [atFloor(min - pad), max + pad];
  }

  const pad = (max - min) * 0.12;
  return [atFloor(min - pad), max + pad];
}

function getUpperPercentile(
  values: number[],
  mode: OutlierMode,
): number | null {
  if (mode === "none") {
    return null;
  }
  const finiteValues = values.filter((value) => Number.isFinite(value));
  if (finiteValues.length < 3) {
    return null;
  }

  const sorted = [...finiteValues].sort((a, b) => a - b);
  const q = mode === "p99" ? 0.99 : 0.95;
  const index = Math.max(
    0,
    Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * q)),
  );
  return sorted[index] ?? null;
}

export function applyOutlierCap(values: number[], mode: OutlierMode): number[] {
  const cap = getUpperPercentile(values, mode);
  if (cap == null) {
    return values;
  }
  return values.map((value) => Math.min(value, cap));
}

export function smoothSeries(
  rows: Record<string, number | null>[],
  key: string,
  alpha: number,
): (number | undefined)[] {
  const out: (number | undefined)[] = rows.map(() => undefined);
  // null is a step with no score: no point for the trend, not a 0.
  const points = rows.flatMap((row, index) => {
    const value = row[key];
    return typeof value === "number" ? [{ step: index, loss: value }] : [];
  });
  for (const point of ema(points, alpha)) {
    out[point.step] = point.smoothed;
  }
  return out;
}

export function ema(
  data: LossHistoryItem[],
  alpha: number,
): SmoothedLossItem[] {
  if (data.length === 0) {
    return [];
  }

  const values = data.map((point) => point.loss);
  const isConstant = values.every((value) => value === values[0]);

  let last = 0;
  let count = 0;

  return data.map((point) => {
    const next = point.loss;
    if (!Number.isFinite(next) || isConstant) {
      return { ...point, smoothed: next };
    }

    last = last * alpha + (1 - alpha) * next;
    count += 1;

    const debias = alpha === 1 ? 1 : 1 - alpha ** count;
    return { ...point, smoothed: last / debias };
  });
}

export function seriesTooltipRow(
  value: unknown,
  name: unknown,
  config: Record<string, { label?: unknown }>,
): [string, string] {
  const key = String(name);
  const label = config[key]?.label;
  return [formatMetric(Number(value)), typeof label === "string" ? label : key];
}
