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
// Earlier than this, one long reply would look like a pace.
const PACE_AFTER = 0.1;
const PACE_STEP_MS = 900_000;

export function usedShare({ used, limit }: TokenLimitMeter): number {
  return limit ? used / limit : 0;
}

/** Only a reached limit reads 100%. */
export function usedPercent(meter: TokenLimitMeter): number {
  return meter.reached ? 100 : Math.min(99, Math.floor(usedShare(meter) * 100));
}

/** A server on this computer runs on its hardware, as the backend counts it. */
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

function metersOf(
  limit: TokenLimit | null,
  scopes: readonly TokenLimitScope[],
): TokenLimitMeter[] {
  if (!limit?.enabled) return [];
  return limit.meters.filter(
    ({ scope }) => scope === "all" || scopes.includes(scope),
  );
}

export function fullestMeter(
  limit: TokenLimit | null,
  scopes: readonly TokenLimitScope[] = ["local", "cloud"],
): TokenLimitMeter | null {
  const [fullest] = metersOf(limit, scopes).sort(
    (a, b) => usedShare(b) - usedShare(a),
  );
  return fullest ?? null;
}

/** The meter to mention in a chat with these models: the fullest one, from 80%. */
export function meterToShow(
  limit: TokenLimit | null,
  scopes: readonly TokenLimitScope[],
): TokenLimitMeter | null {
  const fullest = fullestMeter(limit, scopes);
  return fullest && usedShare(fullest) >= TOKEN_LIMIT_WARNING ? fullest : null;
}

/** When a limit is reached if use goes on as it has this period; null when that is after the reset. */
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
    limit?.extra_reply !== "ready" &&
    metersOf(limit, scopes).some(({ reached }) => reached)
  );
}

export function formatUsed(meter: TokenLimitMeter, locale: Locale): string {
  const short = formatCompactNumber(meter.used, locale);
  const looksReached = short === formatCompactNumber(meter.limit ?? 0, locale);
  return looksReached && !meter.reached
    ? formatFullNumber(meter.used, locale)
    : short;
}

export function formatPercent(meter: TokenLimitMeter, locale: Locale): string {
  return (usedPercent(meter) / 100).toLocaleString(locale, {
    style: "percent",
  });
}

export const formatReset = (
  limit: TokenLimit,
  locale: Locale,
  now?: number,
): string => formatMoment(limit.resets_at, limit, locale, now);

/** In the limit's own zone, named only where the viewer's clock is another one. */
export function formatMoment(
  at: number,
  { time_zone }: TokenLimit,
  locale: Locale,
  now = Date.now(),
): string {
  const abroad = time_zone !== (getTimeZone() ?? browserTimeZone());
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

/** Written the way `tokensOf` reads it back: decimal commas where used, but no grouping. */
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

/** null when left empty, NaN when it is not an amount. */
export function tokensOf({ text, unit }: Amount): number | null {
  if (!text.trim()) return null;
  const tokens = Math.round(
    Number(normalizeTypedNumber(text)) * UNIT_SIZE[unit],
  );
  return tokens > 0 ? tokens : Number.NaN;
}
