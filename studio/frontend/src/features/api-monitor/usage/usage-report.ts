// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Must run under node --test, which cannot resolve the "@/" alias.

export const USAGE_RANGES = ["24h", "7d", "30d", "90d"] as const;
export type UsageRange = (typeof USAGE_RANGES)[number];
export const DEFAULT_USAGE_RANGE: UsageRange = "30d";

export function usageRange(value: unknown): UsageRange {
  return USAGE_RANGES.includes(value as UsageRange)
    ? (value as UsageRange)
    : DEFAULT_USAGE_RANGE;
}

export interface UsageTokens {
  requests: number;
  inputTokens: number;
  /** Part of the input; null when no engine reported it. */
  cachedTokens: number | null;
  outputTokens: number;
  totalTokens: number;
}

export interface UsageRow extends UsageTokens {
  id: string;
  label: string;
  detail: string | null;
}

export interface UsageBucket extends UsageTokens {
  /** Epoch ms. */
  start: number;
}

export interface UsageReport {
  range: UsageRange;
  resolution: "hour" | "day";
  totals: UsageTokens;
  previousTotalTokens: number;
  series: UsageBucket[];
  models: UsageRow[];
  keys: UsageRow[];
  endpoints: UsageRow[];
  recording: boolean;
}

export const BREAKDOWNS = ["models", "keys", "endpoints", "time"] as const;
export type Breakdown = (typeof BREAKDOWNS)[number];

export interface ChartPoint {
  start: number;
  cached: number;
  fresh: number;
  output: number;
  total: number;
  requests: number;
}

export function chartPoints(series: readonly UsageBucket[]): ChartPoint[] {
  return series.map((bucket) => {
    const cached = bucket.cachedTokens ?? 0;
    return {
      start: bucket.start,
      cached,
      fresh: Math.max(0, bucket.inputTokens - cached),
      output: bucket.outputTokens,
      total: bucket.totalTokens,
      requests: bucket.requests,
    };
  });
}

export function cacheShare(tokens: UsageTokens): number | null {
  return tokens.cachedTokens === null || tokens.inputTokens === 0
    ? null
    : tokens.cachedTokens / tokens.inputTokens;
}

/** A sliver still shows as something. */
export function shareLabel(share: number): string {
  return share > 0 && share < 0.005 ? "<1%" : `${Math.round(share * 100)}%`;
}

/** Null without an earlier period to compare with. */
export function trendPercent(now: number, before: number): number | null {
  return before > 0 ? Math.round(((now - before) / before) * 100) : null;
}

export function breakdownRows(
  report: UsageReport,
  by: Breakdown,
  timeLabel: (start: number) => string,
): UsageRow[] {
  if (by !== "time") {
    return report[by];
  }
  return report.series
    .filter((bucket) => bucket.requests > 0)
    .map(({ start, ...tokens }) => ({
      ...tokens,
      id: String(start),
      label: timeLabel(start),
      detail: null,
    }))
    .reverse();
}
