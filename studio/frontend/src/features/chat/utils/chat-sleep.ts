// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A sleeping chat is hidden from the sidebar until `sleepUntil` (epoch ms) passes, or while
 *  `sleepEvent` is set. The server decides the same way at read time, so nothing has to be
 *  running when a chat's time comes. */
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

/** The server marks a past sleep with `wokeAt`, but only on lists something loads: a row read
 *  while asleep is woken from that read, or a chat in a closed folder would never be. */
export function sleepIsOver(state: ChatSleepState & { wokeAt?: number | null }, now: number): boolean {
  if (state.wokeAt) return true;
  return !state.sleepEvent && Boolean(state.sleepUntil) && (state.sleepUntil ?? 0) <= now;
}

/** "Until it finishes" covers Deep Research too, which the server tracks apart from chat runs. */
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

/** The moments the Sleep menu offers, soonest first, in the local time zone of `now`. */
export function sleepPresets(now: Date): SleepPreset[] {
  const inThreeHours = now.getTime() + 3 * HOUR_MS;
  const presets: SleepPreset[] = [
    { id: "inHour", at: now.getTime() + HOUR_MS },
    { id: "inThreeHours", at: inThreeHours },
  ];
  // Only while the evening is still the later choice.
  const evening = atHour(now, 0, EVENING_HOUR);
  if (evening > inThreeHours) presets.push({ id: "thisEvening", at: evening });
  const tomorrow = atHour(now, 1, MORNING_HOUR);
  presets.push({ id: "tomorrow", at: tomorrow });
  // Monday of next week; from a Sunday that is tomorrow, which is already listed.
  const daysToMonday = ((8 - now.getDay()) % 7) || 7;
  const nextWeek = atHour(now, daysToMonday, MORNING_HOUR);
  if (nextWeek !== tomorrow) presets.push({ id: "nextWeek", at: nextWeek });
  return presets;
}

/** How soon a chat still listed as asleep past its time is read again. */
export const WAKE_RECHECK_MS = 15_000;
// setTimeout fires at once for a longer delay
const MAX_TIMER_MS = 2 ** 31 - 1;

/** Milliseconds until sleeping `rows` should be read again, or null when none is timed. A row
 *  past its time is one the server still holds asleep (its clock is behind this one), so it is
 *  read again shortly instead of never. */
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

/** "6:00 PM" today, "Mon 9:00 AM" within a week, "Dec 20, 9:00 AM" beyond. */
export function formatWakeTime(at: number, now: number, locale?: string): string {
  const date = new Date(at);
  const today = new Date(now);
  const sameDay =
    date.getFullYear() === today.getFullYear() &&
    date.getMonth() === today.getMonth() &&
    date.getDate() === today.getDate();
  // Gregorian in every locale, as the picker's calendar is: Thai or Persian would name another day.
  const time = { hour: "numeric", minute: "2-digit", calendar: "gregory" } as const;
  if (sameDay) return new Intl.DateTimeFormat(locale, time).format(date);
  if (Math.abs(at - now) < 7 * 24 * HOUR_MS) {
    return new Intl.DateTimeFormat(locale, { weekday: "short", ...time }).format(date);
  }
  return new Intl.DateTimeFormat(locale, {
    month: "short",
    day: "numeric",
    ...time,
  }).format(date);
}

export const SLEEP_TIME_STEP_MINUTES = 30;

/** The times of day the custom picker offers on `day`: every half hour, and on today only those
 *  still ahead. Each is minutes after local midnight. A half hour the clocks skip lands on one
 *  already listed (2:30 becomes 3:30), so it is offered once. */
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

/** Epoch ms of `minutes` after local midnight on `day`. */
export function sleepSlotTime(day: Date, minutes: number): number {
  return new Date(day.getFullYear(), day.getMonth(), day.getDate(), 0, minutes).getTime();
}
