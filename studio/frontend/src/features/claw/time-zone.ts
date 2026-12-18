// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function firstStartZone(
  status: { configured: boolean; timezone: string } | null,
  browserZone: string,
): string | null {
  if (!status || status.configured) return null;
  if (status.timezone !== "UTC" || browserZone === "UTC") return null;
  return browserZone;
}

export function clawTime(ms: number | null, zone: string | undefined, now = Date.now()): string {
  if (!ms) return "";
  const date = new Date(ms);
  const time = { hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: zone } as const;
  const day = (value: Date) => value.toLocaleDateString("en-CA", { timeZone: zone });
  if (day(date) === day(new Date(now))) return date.toLocaleTimeString([], time);
  if (Math.abs(ms - now) < 6 * 86_400_000) {
    return date.toLocaleString([], { weekday: "short", ...time });
  }
  return date.toLocaleString([], { month: "short", day: "numeric", ...time });
}
