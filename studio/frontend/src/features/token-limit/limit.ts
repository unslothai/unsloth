// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Locale } from "../../i18n/messages.ts";
import {
  browserTimeZone,
  getTimeZone,
  withTimeFormat,
} from "../../lib/time-format.ts";
import { normalizeTypedNumber } from "../../lib/typed-number.ts";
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
  resets_at: number;
  extra_reply: "available" | "ready" | "used";
  has_password: boolean;
};

export const TOKEN_LIMIT_WARNING = 0.8;
const DAY_MS = 86_400_000;

export function usedShare({ used, limit }: TokenLimitMeter): number {
  return limit ? used / limit : 0;
}

/** Only a reached limit reads 100%. */
export function usedPercent(meter: TokenLimitMeter): number {
  return meter.reached ? 100 : Math.min(99, Math.floor(usedShare(meter) * 100));
}

/** The meter to mention in chat: the fullest one, from 80%. */
export function meterToShow(limit: TokenLimit | null): TokenLimitMeter | null {
  if (!limit?.enabled) return null;
  const [fullest] = [...limit.meters].sort(
    (a, b) => usedShare(b) - usedShare(a),
  );
  return fullest && usedShare(fullest) >= TOKEN_LIMIT_WARNING ? fullest : null;
}

export function formatUsed(meter: TokenLimitMeter, locale: Locale): string {
  const short = formatCompactNumber(meter.used, locale);
  const looksReached = short === formatCompactNumber(meter.limit ?? 0, locale);
  return looksReached && !meter.reached
    ? formatFullNumber(meter.used, locale)
    : short;
}

/** In the limit's own zone, named only where the viewer's clock is another one. */
export function formatReset(
  { resets_at, time_zone }: TokenLimit,
  locale: Locale,
  now = Date.now(),
): string {
  const abroad = time_zone !== (getTimeZone() ?? browserTimeZone());
  return new Intl.DateTimeFormat(
    locale,
    withTimeFormat(
      {
        weekday: "short",
        ...(resets_at - now >= 6 * DAY_MS && {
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
  ).format(resets_at);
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
