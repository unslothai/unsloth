// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The zone this browser reports, the claw's default for its schedules. */
export function browserTimeZone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  } catch {
    return "UTC";
  }
}

/** The zone to give a claw on its first start, when nothing chose one: the browser's, rather than
 * the settings' UTC default. Null when the claw has started before or a zone was chosen. */
export function firstStartZone(
  status: { configured: boolean; timezone: string } | null,
  browserZone: string,
): string | null {
  if (!status || status.configured) return null;
  if (status.timezone !== "UTC" || browserZone === "UTC") return null;
  return browserZone;
}

/** A time as the claw's jobs show it: in the claw's zone (the zone its schedules are written in)
 * and on a 24-hour clock like the schedules ("weekdays 09:00"), with the weekday within six days
 * and the date beyond. The Jobs tab and the conversation's delivery headers both use it, so one
 * run shows one time. */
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
