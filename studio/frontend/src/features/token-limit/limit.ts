// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Locale } from "../../i18n/messages.ts";
import {
  browserTimeZone,
  getTimeZone,
  withTimeFormat,
} from "../../lib/time-format.ts";
import { normalizeTypedNumber } from "../../lib/typed-number.ts";
import { isLoopbackHost } from "../library/reveal-label.ts";
import {
  formatCompactNumber,
  formatFullNumber,
} from "../profile/utils/stats-format.ts";

export type TokenLimitScope = "all" | "local" | "cloud";

export type TokenLimitMeter = {
  scope: TokenLimitScope;
  used: number;
  limit: number | null;
  reached: boolean;
};

export type TokenLimit = {
  enabled: boolean;
  period: "daily" | "weekly" | "monthly";
  time_zone: string;
  counting: "all" | "new";
  separate: boolean;
  tokens: number | null;
  local_tokens: number | null;
  cloud_tokens: number | null;
  meters: TokenLimitMeter[];
  starts_at: number;
  resets_at: number;
  extra_reply: "available" | "ready" | "used";
  has_password: boolean;
};

export const PERIOD_LABELS = {
  daily: "scheduledTasks.form.daily",
  weekly: "scheduledTasks.form.weekly",
  monthly: "scheduledTasks.form.monthly",
} as const satisfies Record<TokenLimit["period"], string>;

export const SCOPE_LABELS = {
  all: null,
  local: "settings.connectors.kindLocal",
  cloud: "tokenLimit.cloudModels",
} as const satisfies Record<TokenLimitScope, string | null>;

export const TOKEN_LIMIT_WARNING = 0.8;
const DAY_MS = 86_400_000;
const PACE_AFTER = 0.1;
const PACE_STEP_MS = 900_000;

export function usedShare({ used, limit }: TokenLimitMeter): number {
  return limit ? used / limit : 0;
}

export function usedPercent(meter: TokenLimitMeter): number {
  return meter.reached ? 100 : Math.min(99, Math.floor(usedShare(meter) * 100));
}

export function scopeOfConnection(
  baseUrl: string | undefined,
): TokenLimitScope {
  try {
    return baseUrl && isLoopbackHost(new URL(baseUrl).hostname)
      ? "local"
      : "cloud";
  } catch {
    return "cloud";
  }
}

const applies = (scope: TokenLimitScope, scopes?: readonly TokenLimitScope[]) =>
  !scopes || scope === "all" || scopes.includes(scope);

export function fullestMeter(
  limit: TokenLimit | null,
  scopes?: readonly TokenLimitScope[],
): TokenLimitMeter | null {
  if (!limit?.enabled) return null;
  let fullest: TokenLimitMeter | null = null;
  for (const meter of limit.meters) {
    if (!applies(meter.scope, scopes)) continue;
    if (!fullest || usedShare(meter) > usedShare(fullest)) fullest = meter;
  }
  return fullest;
}

export function meterToShow(
  limit: TokenLimit | null,
  scopes: readonly TokenLimitScope[],
): TokenLimitMeter | null {
  const fullest = fullestMeter(limit, scopes);
  return fullest && usedShare(fullest) >= TOKEN_LIMIT_WARNING ? fullest : null;
}

export function reachedAtThisPace(
  limit: TokenLimit,
  now = Date.now(),
): number | null {
  const fullest = fullestMeter(limit);
  const passed = now - limit.starts_at;
  const share = fullest ? usedShare(fullest) : 0;
  if (share <= 0 || share >= 1) return null;
  if (passed < PACE_AFTER * (limit.resets_at - limit.starts_at)) return null;
  const at = limit.starts_at + passed / share;
  if (at >= limit.resets_at) return null;
  return Math.round(at / PACE_STEP_MS) * PACE_STEP_MS;
}

export function isRefusing(
  limit: TokenLimit | null,
  scopes: readonly TokenLimitScope[],
): boolean {
  return (
    limit?.enabled === true &&
    limit.extra_reply !== "ready" &&
    limit.meters.some(({ scope, reached }) => reached && applies(scope, scopes))
  );
}

export function formatUsed(meter: TokenLimitMeter, locale: Locale): string {
  const short = formatCompactNumber(meter.used, locale);
  const looksReached = short === formatCompactNumber(meter.limit ?? 0, locale);
  return looksReached && !meter.reached
    ? formatFullNumber(meter.used, locale)
    : short;
}

export const asPercent = (percent: number, locale: Locale): string =>
  (percent / 100).toLocaleString(locale, { style: "percent" });

export const formatPercent = (
  meter: TokenLimitMeter,
  locale: Locale,
): string => asPercent(usedPercent(meter), locale);

export const formatReset = (
  limit: TokenLimit,
  locale: Locale,
  now?: number,
): string => formatMoment(limit.resets_at, limit, locale, now);

export const localTimeZone = (): string => getTimeZone() ?? browserTimeZone();

export function formatMoment(
  at: number,
  { time_zone }: Pick<TokenLimit, "time_zone">,
  locale: Locale,
  now = Date.now(),
): string {
  const abroad = time_zone !== localTimeZone();
  return new Intl.DateTimeFormat(
    locale,
    withTimeFormat(
      {
        weekday: "short",
        ...(at - now >= 6 * DAY_MS && {
          month: "short",
          day: "numeric",
        }),
        hour: "numeric",
        minute: "2-digit",
        timeZone: time_zone,
        ...(abroad && { timeZoneName: "short" }),
      },
      locale,
    ),
  ).format(at);
}

export type AmountUnit = "thousand" | "million";
export type Amount = { text: string; unit: AmountUnit };

const UNIT_SIZE: Record<AmountUnit, number> = { thousand: 1e3, million: 1e6 };

export function amountOf(tokens: number | null, locale: Locale): Amount {
  const unit = tokens !== null && tokens < 1e6 ? "thousand" : "million";
  const text =
    tokens === null
      ? ""
      : (tokens / UNIT_SIZE[unit]).toLocaleString(locale, {
          maximumFractionDigits: 6,
          numberingSystem: "latn",
          useGrouping: false,
        });
  return { text, unit };
}

export function tokensOf({ text, unit }: Amount): number | null {
  if (!text.trim()) return null;
  const tokens = Math.round(
    Number(normalizeTypedNumber(text)) * UNIT_SIZE[unit],
  );
  return tokens > 0 ? tokens : Number.NaN;
}
