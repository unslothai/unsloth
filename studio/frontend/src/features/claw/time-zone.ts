// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { withTimeFormat } from "../../lib/time-format.ts";

export function firstStartZone(
  status: { configured: boolean; timezone: string } | null,
  browserZone: string,
): string | null {
  if (!status || status.configured) return null;
  if (status.timezone !== "UTC" || browserZone === "UTC") return null;
  return browserZone;
}

export function clawTime(ms: number | null, zone: string | undefined, locale?: string, now = Date.now()): string {
  if (!ms) return "";
  const date = new Date(ms);
  const format = (options: Intl.DateTimeFormatOptions) =>
    date.toLocaleString(locale, withTimeFormat({ ...options, hour: "numeric", minute: "2-digit", timeZone: zone }, locale));
  const day = (value: Date) => value.toLocaleDateString("en-CA", { timeZone: zone });
  if (day(date) === day(new Date(now))) return format({});
  if (Math.abs(ms - now) < 6 * 86_400_000) {
    return format({ weekday: "short" });
  }
  return format({ month: "short", day: "numeric" });
}

/** A run's calendar day in the agent's zone, so a list can be headed by day. */
export function clawDay(
  ms: number,
  zone: string | undefined,
  locale?: string,
  now = Date.now(),
): { key: string; near: "today" | "yesterday" | null; label: string } {
  const key = (value: number) => new Date(value).toLocaleDateString("en-CA", { timeZone: zone });
  const day = key(ms);
  const near = day === key(now) ? "today" : day === key(now - 86_400_000) ? "yesterday" : null;
  const label = new Date(ms).toLocaleDateString(locale, {
    weekday: "long",
    month: "long",
    day: "numeric",
    timeZone: zone,
  });
  return { key: day, near, label };
}

export function clawClock(ms: number, zone: string | undefined, locale?: string): string {
  return new Date(ms).toLocaleTimeString(
    locale,
    withTimeFormat({ hour: "numeric", minute: "2-digit", timeZone: zone }, locale),
  );
}
