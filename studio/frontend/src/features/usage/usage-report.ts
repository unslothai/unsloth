// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { normalizeTypedNumber } from "../../lib/typed-number.ts";

export const USAGE_RANGES = ["24h", "7d", "30d", "90d"] as const;
export type UsageRange = (typeof USAGE_RANGES)[number];

export const USAGE_VIEWS = ["tokens", "cost", "limits"] as const;
export type UsageViewName = (typeof USAGE_VIEWS)[number];
export type UsageMetric = Exclude<UsageViewName, "limits">;

export const USAGE_SOURCES = ["chats", "api", "unsloth"] as const;
export type UsageSource = (typeof USAGE_SOURCES)[number];

export const LOCAL_PROVIDER = "local";
const OTHERS = "others";
// --chart-1 and --chart-2 are both green, so they are kept apart.
const LINE_COLORS = [1, 5, 3, 4, 2].map((n) => `var(--chart-${n})`);
const OTHER_COLOR = "var(--muted-foreground)";

export function oneOf<T extends string>(
  options: readonly T[],
  value: unknown,
  fallback: T,
): T {
  return options.includes(value as T) ? (value as T) : fallback;
}

export interface UsageSearch {
  source?: UsageSource;
  provider?: string;
}

export function validateUsageSearch(
  search: Record<string, unknown>,
): UsageSearch {
  return {
    ...(USAGE_SOURCES.includes(search.source as UsageSource)
      ? { source: search.source as UsageSource }
      : {}),
    ...(typeof search.provider === "string" && search.provider !== ""
      ? { provider: search.provider }
      : {}),
  };
}

export interface UsageCost {
  total: number;
  input: number;
  cacheRead: number;
  cacheWrite: number;
  output: number;
  cacheSavings: number;
  unsplit: number;
  charged: number;
}

export interface UsageTokens {
  requests: number;
  inputTokens: number;
  cachedTokens: number | null;
  cacheKnownInputTokens: number;
  cacheWriteTokens: number;
  outputTokens: number;
  totalTokens: number;
  pricedTokens: number;
  cost: UsageCost | null;
}

export interface UsageRow extends UsageTokens {
  id: string;
  label: string;
  detail: string | null;
  tokenSeries: number[];
  costSeries: number[];
}

export interface UsageProvider extends UsageRow {
  kind: string | null;
}

export interface UsagePrice {
  input: number;
  cachedInput: number;
  output: number;
  source: "custom" | "catalog" | "builtin";
}

export interface UsageModel extends UsageRow {
  provider: string;
  price: UsagePrice | null;
}

export interface UsageBucket extends UsageTokens {
  start: number;
}

export interface UsageReport {
  range: UsageRange;
  resolution: "hour" | "day";
  source: UsageSource | "";
  provider: string;
  totals: UsageTokens;
  previousTotalTokens: number;
  series: UsageBucket[];
  providers: UsageProvider[];
  models: UsageModel[];
  keys: UsageRow[];
  endpoints: UsageRow[];
  recording: boolean;
  pricesUpdatedAt: number | null;
}

const PRICES_STALE_MS = 24 * 60 * 60 * 1000;

export function needsPrices(report: UsageReport, now: number): boolean {
  const { providers, pricesUpdatedAt } = report;
  return (
    providers.some(({ kind }) => kind !== LOCAL_PROVIDER) &&
    now - (pricesUpdatedAt ?? 0) > PRICES_STALE_MS
  );
}

export function amount(tokens: UsageTokens, metric: UsageMetric): number {
  return metric === "cost" ? (tokens.cost?.total ?? 0) : tokens.totalTokens;
}

export function share(
  tokens: UsageTokens,
  of: UsageTokens,
  metric: UsageMetric,
): number {
  const whole = amount(of, metric);
  return whole > 0 ? amount(tokens, metric) / whole : 0;
}

export function byAmount<T extends UsageTokens>(
  rows: readonly T[],
  metric: UsageMetric,
): T[] {
  return [...rows].sort(
    (a, b) =>
      amount(b, metric) - amount(a, metric) || b.totalTokens - a.totalTokens,
  );
}

export function providerColors(
  providers: readonly UsageProvider[],
): (id: string) => string {
  const ranked = byAmount(providers, "tokens").map(({ id }) => id);
  return (id) => LINE_COLORS[ranked.indexOf(id)] ?? OTHER_COLOR;
}

export interface ChartLine {
  id: string;
  label: string;
  color: string;
  values: number[];
}

export function chartLines(
  report: UsageReport,
  metric: UsageMetric,
): ChartLine[] {
  const color = providerColors(report.providers);
  const series = (row: UsageRow) =>
    metric === "cost" ? row.costSeries : row.tokenSeries;
  const shown = byAmount(report.providers, "tokens").filter(
    (row) =>
      (!report.provider || row.id === report.provider) &&
      amount(row, metric) > 0,
  );
  const line = (row: UsageProvider): ChartLine => ({
    id: row.id,
    label: row.label,
    color: color(row.id),
    values: series(row),
  });
  const own = shown.filter((row) => color(row.id) !== OTHER_COLOR);
  const rest = shown.filter((row) => !own.includes(row));
  if (rest.length < 2) {
    return shown.map(line);
  }
  return [
    ...own.map(line),
    {
      id: OTHERS,
      label: `${rest.length} others`,
      color: OTHER_COLOR,
      values: report.series.map((_, index) =>
        rest.reduce((sum, row) => sum + series(row)[index], 0),
      ),
    },
  ];
}

const ink = (percent: number) =>
  `color-mix(in oklab, var(--foreground) ${percent}%, var(--card))`;

export type TokenKind =
  | "input"
  | "cacheRead"
  | "cacheWrite"
  | "output"
  | "unsplit";

export const TOKEN_KINDS: Record<TokenKind, { label: string; color: string }> =
  {
    input: { label: "New input", color: ink(60) },
    cacheRead: { label: "Cached input", color: ink(28) },
    cacheWrite: { label: "Cache writes", color: ink(44) },
    output: { label: "Output", color: ink(95) },
    unsplit: { label: "Not split by type", color: ink(74) },
  };

export function chargedPart({
  cost,
  pricedTokens,
  totalTokens,
}: UsageTokens): "all" | "some" | "none" {
  if (!cost || cost.charged <= 0) {
    return "none";
  }
  return cost.total - cost.charged < 0.000_01 && pricedTokens >= totalTokens
    ? "all"
    : "some";
}

export function newInput(tokens: UsageTokens): number {
  return Math.max(
    0,
    tokens.inputTokens - (tokens.cachedTokens ?? 0) - tokens.cacheWriteTokens,
  );
}

export function amountsByKind(
  tokens: UsageTokens,
  metric: UsageMetric,
): { kind: TokenKind; value: number }[] {
  const values: Record<TokenKind, number> =
    metric === "cost"
      ? {
          input: tokens.cost?.input ?? 0,
          cacheRead: tokens.cost?.cacheRead ?? 0,
          cacheWrite: tokens.cost?.cacheWrite ?? 0,
          output: tokens.cost?.output ?? 0,
          unsplit: tokens.cost?.unsplit ?? 0,
        }
      : {
          input: newInput(tokens),
          cacheRead: tokens.cachedTokens ?? 0,
          cacheWrite: tokens.cacheWriteTokens,
          output: tokens.outputTokens,
          unsplit: 0,
        };
  return (Object.keys(TOKEN_KINDS) as TokenKind[])
    .map((kind) => ({ kind, value: values[kind] }))
    .filter(({ value }) => value > 0);
}

export function cacheShare(tokens: UsageTokens): number | null {
  return tokens.cachedTokens === null || tokens.cacheKnownInputTokens === 0
    ? null
    : tokens.cachedTokens / tokens.cacheKnownInputTokens;
}

export function cacheUnknownInput(tokens: UsageTokens): number {
  const unknown = tokens.inputTokens - tokens.cacheKnownInputTokens;
  return tokens.cachedTokens !== null && unknown >= tokens.inputTokens * 0.01
    ? unknown
    : 0;
}

export function shareLabel(value: number): string {
  if (value > 0 && value < 0.001) {
    return "<0.1%";
  }
  return `${(value * 100).toFixed(value < 0.1 ? 1 : 0)}%`;
}

export function trendPercent(now: number, before: number): number | null {
  return before > 0 ? Math.round(((now - before) / before) * 100) : null;
}

export type BreakdownBy = "models" | "time" | "keys" | "endpoints";

export function busyPeriods(report: UsageReport): UsageBucket[] {
  return report.series.filter(({ requests }) => requests > 0).reverse();
}

export function formatCost(value: number, locale: string): string {
  const dollars = (digits: number, of: number) =>
    new Intl.NumberFormat(locale, {
      style: "currency",
      currency: "USD",
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(of);
  return value > 0 && value < 0.01 ? `<${dollars(2, 0.01)}` : dollars(2, value);
}

const MAX_PRICE = 1e6;

export function parsePrice(text: string): number | null {
  const value = text.trim() ? Number(normalizeTypedNumber(text)) : Number.NaN;
  return value >= 0 && value <= MAX_PRICE ? value : null;
}

export function priceText(value: number | undefined, locale: string): string {
  return (
    value?.toLocaleString(locale, {
      maximumFractionDigits: 6,
      numberingSystem: "latn",
      useGrouping: false,
    }) ?? ""
  );
}

export function formatPrice(value: number, locale: string): string {
  return new Intl.NumberFormat(locale, {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: 6,
  }).format(value);
}
