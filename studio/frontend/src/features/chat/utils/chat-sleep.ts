// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatDate } from "../../../lib/intl-cache.ts";

export interface ChatSleepState {
  sleepUntil?: number | null;
  sleepEvent?: string | null;
}

export type SleepPresetId =
  | "inHour"
  | "inThreeHours"
  | "thisEvening"
  | "tomorrow"
  | "nextWeek";

export interface SleepPreset {
  id: SleepPresetId;
  at: number;
}

const HOUR_MS = 3_600_000;
const MORNING_HOUR = 9;
const EVENING_HOUR = 18;

export function isAsleep(state: ChatSleepState, now: number): boolean {
  return Boolean(state.sleepEvent) || (state.sleepUntil ?? 0) > now;
}

/** Over at its time even without `wokeAt`: the Sleeping list drops such a chat, so it never gets one. */
export function sleepIsOver(state: ChatSleepState & { wokeAt?: number | null }, now: number): boolean {
  if (state.wokeAt) return true;
  return !state.sleepEvent && Boolean(state.sleepUntil) && (state.sleepUntil ?? 0) <= now;
}

export async function anyRunGoesOn(
  threadIds: readonly string[],
  ask: {
    chatRuns: (threadId: string) => Promise<readonly unknown[]>;
    research: (threadId: string) => Promise<{ activeRun: unknown | null }>;
  },
): Promise<boolean> {
  const found = await Promise.all(
    threadIds.flatMap((id) => [
      ask.chatRuns(id).then((runs) => runs.length > 0),
      ask.research(id).then((state) => state.activeRun !== null),
    ]),
  );
  return found.some(Boolean);
}

function atHour(day: Date, addDays: number, hour: number): number {
  // Calendar arithmetic, not +24h: a daylight-saving day is 23 or 25 hours long.
  return new Date(
    day.getFullYear(),
    day.getMonth(),
    day.getDate() + addDays,
    hour,
  ).getTime();
}

export function sleepPresets(now: Date): SleepPreset[] {
  const inThreeHours = now.getTime() + 3 * HOUR_MS;
  const presets: SleepPreset[] = [
    { id: "inHour", at: now.getTime() + HOUR_MS },
    { id: "inThreeHours", at: inThreeHours },
  ];
  const evening = atHour(now, 0, EVENING_HOUR);
  if (evening > inThreeHours) presets.push({ id: "thisEvening", at: evening });
  const tomorrow = atHour(now, 1, MORNING_HOUR);
  presets.push({ id: "tomorrow", at: tomorrow });
  const daysToMonday = ((8 - now.getDay()) % 7) || 7;
  const nextWeek = atHour(now, daysToMonday, MORNING_HOUR);
  if (nextWeek !== tomorrow) presets.push({ id: "nextWeek", at: nextWeek });
  return presets;
}

export const WAKE_RECHECK_MS = 15_000;
// setTimeout fires at once for a longer delay
const MAX_TIMER_MS = 2 ** 31 - 1;

/** Milliseconds until a sleeping row is due a read, or null. Overdue rows (server clock behind) are read again soon. */
export function wakeCheckDelay(
  rows: readonly ChatSleepState[],
  now: number,
): number | null {
  let delay: number | null = null;
  for (const row of rows) {
    if (!row.sleepUntil) continue;
    const wait = row.sleepUntil > now ? row.sleepUntil - now + 250 : WAKE_RECHECK_MS;
    if (delay === null || wait < delay) delay = wait;
  }
  return delay === null ? null : Math.min(delay, MAX_TIMER_MS);
}

// Gregorian, as the picker's calendar is: Thai or Persian would show other dates.
const WAKE_TIME = { hour: "numeric", minute: "2-digit", calendar: "gregory" } as const;
const WAKE_WEEKDAY = { weekday: "short", ...WAKE_TIME } as const;
const WAKE_DATE = { month: "short", day: "numeric", ...WAKE_TIME } as const;

// Cached formatters: the sidebar formats every row's presets on each render, and building one
// costs far more than formatting. The cache drops them when the OS time zone changes.
export function formatWakeTime(at: number, now: number, locale?: string): string {
  const date = new Date(at);
  const today = new Date(now);
  const sameDay =
    date.getFullYear() === today.getFullYear() &&
    date.getMonth() === today.getMonth() &&
    date.getDate() === today.getDate();
  if (sameDay) return formatDate(date, locale, WAKE_TIME);
  if (Math.abs(at - now) < 7 * 24 * HOUR_MS) {
    return formatDate(date, locale, WAKE_WEEKDAY);
  }
  return formatDate(date, locale, WAKE_DATE);
}

export const SLEEP_TIME_STEP_MINUTES = 30;

export function sleepTimeSlots(day: Date, now: Date): number[] {
  const slots: number[] = [];
  const seen = new Set<number>();
  for (let minutes = 0; minutes < 24 * 60; minutes += SLEEP_TIME_STEP_MINUTES) {
    const at = sleepSlotTime(day, minutes);
    if (at <= now.getTime() || seen.has(at)) continue;
    seen.add(at);
    slots.push(minutes);
  }
  return slots;
}

export function sleepSlotTime(day: Date, minutes: number): number {
  return new Date(day.getFullYear(), day.getMonth(), day.getDate(), 0, minutes).getTime();
}
