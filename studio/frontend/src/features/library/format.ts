// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InterpolationValues, Locale, TranslationKey } from "@/i18n";
import { formatRelativeTime } from "../../i18n/relative-time.ts";
import { scaleBytes } from "../hub/lib/format.ts";
import { formatDate, formatNumber } from "../../lib/intl-cache.ts";
import { displayDay, withTimeFormat } from "../../lib/time-format.ts";

type Translate = (key: TranslationKey, values?: InterpolationValues) => string;

const yesterdayFormatters = new Map<Locale, Intl.RelativeTimeFormat>();

function yesterday(locale: Locale): string {
  let formatter = yesterdayFormatters.get(locale);
  if (!formatter) {
    formatter = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
    yesterdayFormatters.set(locale, formatter);
  }
  return formatter.format(-1, "day");
}

const DAY_MS = 86_400_000;

function startOfDay(date: Date): number {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

/** Changes when a card's date may read differently: "9:17 AM" becomes "Yesterday" at midnight, and 10:17 elsewhere. */
export function currentDay(): string {
  return `${displayDay(Date.now()).toDateString()} ${new Date().getTimezoneOffset()}`;
}

export function formatCardTime(ts: number, locale: Locale, now: number = Date.now()): string {
  if (!Number.isFinite(ts)) return "";
  const day = displayDay(ts);
  const today = displayDay(now);
  // Rounded: DST days are 23 or 25 hours long.
  const days = Math.round((startOfDay(today) - startOfDay(day)) / DAY_MS);
  if (days === 0) {
    return formatDate(new Date(ts), locale, withTimeFormat({ hour: "numeric", minute: "2-digit" }, locale));
  }
  if (days === 1) {
    const word = yesterday(locale);
    return word.charAt(0).toLocaleUpperCase(locale) + word.slice(1);
  }
  if (days > 1 && days < 7) return formatDate(day, locale, { weekday: "long" });
  return formatDate(day, locale, {
    month: "short",
    day: "numeric",
    year: day.getFullYear() === today.getFullYear() ? undefined : "numeric",
  });
}

export function formatActivityTime(ts: number, locale: Locale, t: Translate): string {
  const elapsed = Date.now() - ts;
  if (elapsed < -60_000) return formatCardTime(ts, locale);
  const minutes = Math.floor(elapsed / 60_000);
  if (minutes < 1) return t("library.list.justNow");
  if (minutes < 60) return formatRelativeTime(locale, -minutes, "minute");
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return formatRelativeTime(locale, -hours, "hour");
  const days = Math.round((startOfDay(displayDay(Date.now())) - startOfDay(displayDay(ts))) / DAY_MS);
  if (days <= 1) return yesterday(locale);
  if (days < 7) return formatRelativeTime(locale, -days, "day");
  return formatCardTime(ts, locale);
}

const SIZE_UNITS = [
  "library.size.bytes",
  "library.size.kilobytes",
  "library.size.megabytes",
  "library.size.gigabytes",
  "library.size.terabytes",
] as const satisfies readonly TranslationKey[];

export function formatSize(bytes: number | null, locale: Locale, t: Translate): string | null {
  if (bytes === null) return null;
  const { value, unit, decimals } = scaleBytes(bytes);
  const formatted = formatNumber(value, locale, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
    useGrouping: false,
  });
  return t(SIZE_UNITS[unit], { value: formatted });
}

export function formatItemCount(count: number, t: Translate): string {
  return t(count === 1 ? "library.itemCountOne" : "library.itemCount", { count });
}
