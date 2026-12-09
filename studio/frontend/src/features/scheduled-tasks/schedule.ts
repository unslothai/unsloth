// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { withTimeFormat } from "../../lib/time-format.ts";

/** Mirrors core/scheduled_tasks/schedule.py: hourly intervals use elapsed time; calendar schedules use the task's zone. */
export type TaskSchedule =
  | { kind: "once"; at: string }
  | { kind: "hourly"; hours: number; between?: [string, string]; days?: number[]; until?: string }
  | { kind: "daily"; time: string; every?: number; start?: string; until?: string }
  | { kind: "weekly"; time: string; days: number[]; every?: number; start?: string; until?: string }
  | { kind: "monthly"; time: string; day: number; every?: number; start?: string; until?: string };

export type RepeatKind = "once" | "hourly" | "daily" | "weekdays" | "weekly" | "monthly" | "custom";

export const REPEAT_KINDS: readonly RepeatKind[] = [
  "once",
  "hourly",
  "daily",
  "weekdays",
  "weekly",
  "monthly",
  "custom",
];

export type IntervalUnit = "days" | "weeks" | "months";
export const INTERVAL_UNITS: readonly IntervalUnit[] = ["days", "weeks", "months"];
export const MAX_EVERY = 99;

const KIND_UNIT = { daily: "days", weekly: "weeks", monthly: "months" } as const;
const UNIT_NAME = { days: "day", weeks: "week", months: "month" } as const;
const EVERY_KEY = { daily: "everyDays", weekly: "everyWeeks", monthly: "everyMonths" } as const;

type Calendar = Extract<TaskSchedule, { kind: "daily" | "weekly" | "monthly" }>;

function isInterval(schedule: TaskSchedule): schedule is Calendar & { every: number } {
  return (
    (schedule.kind === "daily" || schedule.kind === "weekly" || schedule.kind === "monthly") &&
    (schedule.every ?? 1) > 1
  );
}

export const ISO_WEEKDAYS = [1, 2, 3, 4, 5, 6, 7] as const;
const WORKDAYS = [1, 2, 3, 4, 5];

export interface ScheduleForm {
  repeat: RepeatKind;
  hours: number;
  time: string;
  date: string;
  days: number[];
  dayOfMonth: number;
  every: number;
  unit: IntervalUnit;
  start: string;
  windowed: boolean;
  windowFrom: string;
  windowTo: string;
  hourDays: number[];
  /** "" = never. */
  until: string;
}

const CLOCK = /^([01]\d|2[0-3]):[0-5]\d$/;
const DATE = /^\d{4}-\d{2}-\d{2}$/;
/** Mirrors the server: a real calendar day from 1970 to 2999. */
const START_DAY = /^(19[7-9]\d|2\d{3})-\d{2}-\d{2}$/;

export function isLocalDay(value: string): boolean {
  const time = Date.parse(`${value}T00:00:00Z`);
  return START_DAY.test(value) && Number.isFinite(time) && new Date(time).toISOString().startsWith(value);
}

function pad(value: number): string {
  return String(value).padStart(2, "0");
}

export function localDateKey(date: Date): string {
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function isWorkdays(days: readonly number[]): boolean {
  return days.length === WORKDAYS.length && WORKDAYS.every((day) => days.includes(day));
}

export function zoneDateKey(now: Date, timeZone?: string, days = 0): string {
  let key: string;
  try {
    key = dateFormat("en-CA", { timeZone, year: "numeric", month: "2-digit", day: "2-digit" }).format(now);
  } catch {
    key = localDateKey(now);
  }
  if (!days) return key;
  const day = new Date(`${key}T00:00:00Z`);
  day.setUTCDate(day.getUTCDate() + days);
  return day.toISOString().slice(0, 10);
}

/** For a new task only: moves the date defaults the user has not touched onto the new zone's calendar. */
export function rezoneForm(form: ScheduleForm, now: Date, from: string, to: string): ScheduleForm {
  const before = defaultScheduleForm(now, from);
  const after = defaultScheduleForm(now, to);
  const moved = { ...form };
  if (form.date === before.date) moved.date = after.date;
  if (form.start === before.start) moved.start = after.start;
  if (form.dayOfMonth === before.dayOfMonth) moved.dayOfMonth = after.dayOfMonth;
  if (form.days.join() === before.days.join()) moved.days = after.days;
  return moved;
}

/** A new task: daily 09:00, other kinds pre-filled from today; a one-time task starts tomorrow. */
export function defaultScheduleForm(now: Date, timeZone?: string): ScheduleForm {
  const today = new Date(`${zoneDateKey(now, timeZone)}T00:00:00Z`);
  return {
    repeat: "daily",
    hours: 1,
    time: "09:00",
    date: zoneDateKey(now, timeZone, 1),
    days: [today.getUTCDay() || 7],
    dayOfMonth: today.getUTCDate(),
    every: 2,
    unit: "weeks",
    start: zoneDateKey(now, timeZone),
    windowed: false,
    windowFrom: "09:00",
    windowTo: "17:00",
    hourDays: [...ISO_WEEKDAYS],
    until: "",
  };
}

const sortedDays = (days: readonly number[]) => [...new Set(days)].sort((a, b) => a - b);

export function formFromSchedule(schedule: TaskSchedule, now: Date, timeZone?: string): ScheduleForm {
  const form = defaultScheduleForm(now, timeZone);
  form.until = (schedule.kind !== "once" && schedule.until) || "";
  if (isInterval(schedule)) {
    return {
      ...form,
      repeat: "custom",
      unit: KIND_UNIT[schedule.kind],
      every: schedule.every,
      start: schedule.start ?? form.start,
      time: schedule.time,
      days: schedule.kind === "weekly" ? [...schedule.days] : form.days,
      dayOfMonth: schedule.kind === "monthly" ? schedule.day : form.dayOfMonth,
    };
  }
  switch (schedule.kind) {
    case "once": {
      const [date, time] = schedule.at.split("T");
      return { ...form, repeat: "once", date, time };
    }
    case "hourly": {
      const { between, days } = schedule;
      return {
        ...form,
        repeat: "hourly",
        hours: schedule.hours,
        windowed: Boolean(between ?? days),
        windowFrom: between?.[0] ?? (days ? "00:00" : form.windowFrom),
        windowTo: between?.[1] ?? (days ? "23:59" : form.windowTo),
        hourDays: days ? [...days] : form.hourDays,
      };
    }
    case "daily":
      return { ...form, repeat: "daily", time: schedule.time };
    case "weekly":
      return isWorkdays(schedule.days)
        ? { ...form, repeat: "weekdays", time: schedule.time }
        : { ...form, repeat: "weekly", time: schedule.time, days: [...schedule.days] };
    case "monthly":
      return { ...form, repeat: "monthly", time: schedule.time, dayOfMonth: schedule.day };
  }
}

export function scheduleFromForm(form: ScheduleForm): TaskSchedule {
  const schedule = scheduleBody(form);
  return schedule.kind === "once" || !form.until ? schedule : { ...schedule, until: form.until };
}

function scheduleBody(form: ScheduleForm): TaskSchedule {
  switch (form.repeat) {
    case "once":
      return { kind: "once", at: `${form.date}T${form.time}` };
    case "hourly": {
      if (!form.windowed) return { kind: "hourly", hours: form.hours };
      const days = sortedDays(form.hourDays);
      const some = days.length < ISO_WEEKDAYS.length;
      // A whole-day window on some days is the days-only form.
      const wholeDay = form.windowFrom === "00:00" && form.windowTo === "23:59";
      return {
        kind: "hourly",
        hours: form.hours,
        ...(some && wholeDay ? {} : { between: [form.windowFrom, form.windowTo] as [string, string] }),
        ...(some ? { days } : {}),
      };
    }
    case "daily":
      return { kind: "daily", time: form.time };
    case "weekdays":
      return { kind: "weekly", time: form.time, days: [...WORKDAYS] };
    case "weekly":
      return { kind: "weekly", time: form.time, days: sortedDays(form.days) };
    case "monthly":
      return { kind: "monthly", time: form.time, day: form.dayOfMonth };
    case "custom": {
      const interval = form.every === 1 ? {} : { every: form.every, start: form.start };
      switch (form.unit) {
        case "days":
          return { kind: "daily", time: form.time, ...interval };
        case "weeks":
          return { kind: "weekly", time: form.time, days: sortedDays(form.days), ...interval };
        case "months":
          return { kind: "monthly", time: form.time, day: form.dayOfMonth, ...interval };
      }
    }
  }
}

export function scheduleFormComplete(form: ScheduleForm): boolean {
  if (form.repeat !== "once" && form.until !== "") {
    if (!isLocalDay(form.until)) return false;
    if (form.repeat === "custom" && form.every > 1 && form.until < form.start) return false;
  }
  if (form.repeat === "hourly") {
    return (
      Number.isInteger(form.hours) &&
      form.hours >= 1 &&
      form.hours <= 24 &&
      (!form.windowed ||
        (CLOCK.test(form.windowFrom) &&
          CLOCK.test(form.windowTo) &&
          form.windowFrom < form.windowTo &&
          form.hourDays.length > 0))
    );
  }
  if (!CLOCK.test(form.time)) return false;
  switch (form.repeat) {
    case "once":
      return DATE.test(form.date);
    case "weekly":
      return form.days.length > 0;
    case "monthly":
      return Number.isInteger(form.dayOfMonth) && form.dayOfMonth >= 1 && form.dayOfMonth <= 31;
    case "custom":
      return (
        Number.isInteger(form.every) &&
        form.every >= 1 &&
        form.every <= MAX_EVERY &&
        (form.every === 1 || isLocalDay(form.start)) &&
        (form.unit !== "weeks" || form.days.length > 0) &&
        (form.unit !== "months" ||
          (Number.isInteger(form.dayOfMonth) && form.dayOfMonth >= 1 && form.dayOfMonth <= 31))
      );
    default:
      return true;
  }
}

const formatters = new Map<
  string,
  Intl.DateTimeFormat | Intl.ListFormat | Intl.RelativeTimeFormat | Intl.NumberFormat
>();

function dateFormat(locale: string, options: Intl.DateTimeFormatOptions): Intl.DateTimeFormat {
  const key = `date|${locale}|${JSON.stringify(options)}`;
  let format = formatters.get(key) as Intl.DateTimeFormat | undefined;
  if (!format) {
    format = new Intl.DateTimeFormat(locale, options);
    formatters.set(key, format);
  }
  return format;
}

function listFormat(locale: string, options: Intl.ListFormatOptions): Intl.ListFormat {
  const key = `list|${locale}|${JSON.stringify(options)}`;
  let format = formatters.get(key) as Intl.ListFormat | undefined;
  if (!format) {
    format = new Intl.ListFormat(locale, options);
    formatters.set(key, format);
  }
  return format;
}

function relativeFormat(locale: string): Intl.RelativeTimeFormat {
  const key = `relative|${locale}`;
  let format = formatters.get(key) as Intl.RelativeTimeFormat | undefined;
  if (!format) {
    format = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
    formatters.set(key, format);
  }
  return format;
}

function unitFormat(locale: string, unit: IntervalUnit): Intl.NumberFormat {
  const key = `unit|${locale}|${unit}`;
  let format = formatters.get(key) as Intl.NumberFormat | undefined;
  if (!format) {
    format = new Intl.NumberFormat(locale, { style: "unit", unit: UNIT_NAME[unit], unitDisplay: "long" });
    formatters.set(key, format);
  }
  return format;
}

export function formatInterval(every: number, unit: IntervalUnit, locale: string): string {
  return unitFormat(locale, unit).format(every);
}

/** The unit's name for a count ("weeks"), without the number; a dual that drops the number reads as 10. */
export function intervalUnitName(unit: IntervalUnit, every: number, locale: string): string {
  const format = unitFormat(locale, unit);
  const count = Number.isInteger(every) && every > 0 ? every : 2;
  let parts = format.formatToParts(count);
  if (count !== 1 && !parts.some((part) => part.type === "integer")) parts = format.formatToParts(10);
  return parts
    .filter((part) => part.type === "unit")
    .map((part) => part.value)
    .join("");
}

export function formatClock(time: string, locale: string): string {
  const [hour, minute] = time.split(":").map(Number);
  const options = withTimeFormat({ hour: "numeric", minute: "2-digit", timeZone: "UTC" }, locale);
  return dateFormat(locale, options).format(Date.UTC(2000, 0, 1, hour, minute));
}

export function clockFace(locale: string): { twelve: boolean; periodFirst: boolean; periods: [string, string] } {
  const format = dateFormat(locale, withTimeFormat({ hour: "numeric", minute: "2-digit", timeZone: "UTC" }, locale));
  const parts = (hour: number) => format.formatToParts(Date.UTC(2000, 0, 1, hour));
  const morning = parts(9);
  const at = (type: string) => morning.findIndex((part) => part.type === type);
  const word = (list: Intl.DateTimeFormatPart[]) => list.find((part) => part.type === "dayPeriod")?.value ?? "";
  return { twelve: at("dayPeriod") >= 0, periodFirst: at("dayPeriod") >= 0 && at("dayPeriod") < at("hour"), periods: [word(parts(11)), word(parts(13))] };
}

export function formatDay(day: string, locale: string): string {
  const [year, month, date] = day.split("-").map(Number);
  // Gregorian like the date picker, even where a locale defaults otherwise (Thai, Persian).
  return dateFormat(locale, { dateStyle: "medium", timeZone: "UTC", calendar: "gregory" }).format(Date.UTC(year, month - 1, date));
}

/** A time zone as briefly as the locale names it ("PT", "MEZ"), else its offset at `at` ("GMT+3"). */
export function zoneLabel(timeZone: string, locale: string, at: number): string {
  const name = (style: "short" | "shortGeneric") => {
    try {
      return (
        dateFormat(locale, { timeZone, timeZoneName: style })
          .formatToParts(at)
          .find((part) => part.type === "timeZoneName")?.value ?? ""
      );
    } catch {
      return "";
    }
  };
  // The generic name holds across daylight saving, but past an abbreviation it is a phrase.
  const generic = name("shortGeneric");
  const specific = name("short");
  if (generic && !/\s/.test(generic) && (!specific || generic.length <= specific.length)) {
    return generic;
  }
  return specific || timeZone;
}

export function weekdayName(day: number, locale: string, width: "short" | "long"): string {
  // 2024-01-01 was a Monday, so day d of that week is ISO weekday d.
  return dateFormat(locale, { weekday: width, timeZone: "UTC" }).format(Date.UTC(2024, 0, day));
}

/** Short weekday names via the long list style (the short style writes English as "Mon, Wed, & Fri"). */
export function formatWeekdays(days: readonly number[], locale: string): string {
  return listFormat(locale, { style: "long", type: "conjunction" }).format(
    days.map((day) => weekdayName(day, locale, "short")),
  );
}

/** One string per meaning: days sorted, an absent interval and a plain one alike. */
function canonical(schedule: TaskSchedule): string {
  switch (schedule.kind) {
    case "once":
      return JSON.stringify({ kind: schedule.kind, at: schedule.at });
    case "hourly": {
      // Days-only is a whole-day window, and all seven days is no restriction.
      const windowed = Boolean(schedule.between ?? schedule.days);
      const days = sortedDays(schedule.days ?? ISO_WEEKDAYS);
      return JSON.stringify({
        kind: schedule.kind,
        hours: schedule.hours,
        between: windowed ? (schedule.between ?? ["00:00", "23:59"]) : undefined,
        days: windowed && days.length < ISO_WEEKDAYS.length ? days : undefined,
        until: schedule.until,
      });
    }
    default:
      return JSON.stringify({
        kind: schedule.kind,
        time: schedule.time,
        days: schedule.kind === "weekly" ? sortedDays(schedule.days) : undefined,
        day: schedule.kind === "monthly" ? schedule.day : undefined,
        every: (schedule.every ?? 1) === 1 ? undefined : schedule.every,
        start: schedule.start,
        until: schedule.until,
      });
  }
}

export function sameSchedule(a: TaskSchedule, b: TaskSchedule): boolean {
  return canonical(a) === canonical(b);
}

export type ScheduleSummary =
  | { key: "hourly"; values: Record<string, never> }
  | { key: "everyHours"; values: { hours: number } }
  | { key: "once"; values: { date: string; time: string } }
  | { key: "daily" | "weekdays"; values: { time: string } }
  | { key: "weekly"; values: { days: string; time: string } }
  | { key: "monthly"; values: { day: number; time: string } }
  | { key: "everyDays"; values: { interval: string; time: string } }
  | { key: "everyWeeks"; values: { interval: string; days: string; time: string } }
  | { key: "everyMonths"; values: { interval: string; day: number; time: string } };

export function summarizeSchedule(schedule: TaskSchedule, locale: string): ScheduleSummary {
  if (schedule.kind === "hourly") {
    return schedule.hours === 1
      ? { key: "hourly", values: {} }
      : { key: "everyHours", values: { hours: schedule.hours } };
  }
  const clock = schedule.kind === "once" ? schedule.at.split("T")[1] : schedule.time;
  const time = formatClock(clock, locale);
  if (isInterval(schedule)) {
    const interval = formatInterval(schedule.every, KIND_UNIT[schedule.kind], locale);
    if (schedule.kind === "weekly") {
      return { key: "everyWeeks", values: { interval, days: formatWeekdays(schedule.days, locale), time } };
    }
    if (schedule.kind === "monthly") return { key: "everyMonths", values: { interval, day: schedule.day, time } };
    return { key: "everyDays", values: { interval, time } };
  }
  switch (schedule.kind) {
    case "once":
      return { key: "once", values: { date: formatDay(schedule.at.split("T")[0], locale), time } };
    case "daily":
      return { key: "daily", values: { time } };
    case "weekly":
      if (schedule.days.length === ISO_WEEKDAYS.length) return { key: "daily", values: { time } };
      if (isWorkdays(schedule.days)) return { key: "weekdays", values: { time } };
      return { key: "weekly", values: { days: formatWeekdays(schedule.days, locale), time } };
    case "monthly":
      return { key: "monthly", values: { day: schedule.day, time } };
  }
}

export interface ScheduleExtras {
  window?: { from: string; to: string };
  days?: string;
  until?: string;
}

export function scheduleExtras(schedule: TaskSchedule, locale: string): ScheduleExtras {
  if (schedule.kind === "once") return {};
  const extras: ScheduleExtras = {};
  if (schedule.kind === "hourly") {
    if (schedule.between) {
      extras.window = { from: formatClock(schedule.between[0], locale), to: formatClock(schedule.between[1], locale) };
    }
    if (schedule.days) extras.days = formatWeekdays(sortedDays(schedule.days), locale);
  }
  if (schedule.until) extras.until = formatDay(schedule.until, locale);
  return extras;
}

/** The Repeats column: the cadence alone; weekly is the days themselves. */
export type RepeatsSummary =
  | { key: "once" | "hourly" | "daily" | "weekdays" }
  | { key: "everyHours"; hours: number }
  | { key: "weekly"; days: string }
  | { key: "monthly"; day: number }
  | { key: "everyDays" | "everyWeeks" | "everyMonths"; interval: string };

export function summarizeRepeats(schedule: TaskSchedule, locale: string): RepeatsSummary {
  if (isInterval(schedule)) {
    return {
      key: EVERY_KEY[schedule.kind],
      interval: formatInterval(schedule.every, KIND_UNIT[schedule.kind], locale),
    };
  }
  switch (schedule.kind) {
    case "hourly":
      return schedule.hours === 1
        ? { key: "hourly" }
        : { key: "everyHours", hours: schedule.hours };
    case "once":
    case "daily":
      return { key: schedule.kind };
    case "weekly":
      if (schedule.days.length === ISO_WEEKDAYS.length) return { key: "daily" };
      if (isWorkdays(schedule.days)) return { key: "weekdays" };
      return {
        key: "weekly",
        days: listFormat(locale, { style: "short", type: "unit" }).format(
          schedule.days.map((day) => weekdayName(day, locale, "short")),
        ),
      };
    case "monthly":
      return { key: "monthly", day: schedule.day };
  }
}

/** The day in `timeZone` (default: this browser's), so it agrees with a time shown in that zone. */
export function formatRunDay(
  epochMs: number,
  now: number,
  locale: string,
  timeZone?: string,
): string {
  const dayStart = (at: number) => {
    const parts = dateFormat("en-US", { timeZone, year: "numeric", month: "numeric", day: "numeric" })
      .formatToParts(at);
    const part = (type: string) => Number(parts.find((entry) => entry.type === type)?.value);
    return Date.UTC(part("year"), part("month") - 1, part("day"));
  };
  // Rounded: a DST change makes one day 23 or 25 hours long.
  const days = Math.round((dayStart(epochMs) - dayStart(now)) / 86_400_000);
  if (days === 0 || days === 1) {
    const word = relativeFormat(locale).format(days, "day");
    return word.charAt(0).toLocaleUpperCase(locale) + word.slice(1);
  }
  return dateFormat(locale, { weekday: "short", month: "short", day: "numeric", timeZone }).format(epochMs);
}

export function relativeTimeParts(
  target: number,
  now: number,
): [number, Intl.RelativeTimeFormatUnit] {
  const seconds = Math.round((target - now) / 1000);
  if (Math.abs(seconds) < 60) return [seconds, "second"];
  const minutes = Math.round(seconds / 60);
  if (Math.abs(minutes) < 60) return [minutes, "minute"];
  const hours = Math.round(minutes / 60);
  if (Math.abs(hours) < 24) return [hours, "hour"];
  const days = Math.round(hours / 24);
  if (Math.abs(days) < 30) return [days, "day"];
  const months = Math.round(days / 30);
  if (Math.abs(months) < 12) return [months, "month"];
  return [Math.round(days / 365), "year"];
}

export function browserTimeZone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  } catch {
    return "UTC";
  }
}

const AUTO_TITLE_LENGTH = 60;

/** A blank name falls back to the instructions' first line, cut at a word near 60 characters. */
export function titleFromPrompt(prompt: string): string {
  const line = prompt.trim().split("\n")[0]?.replace(/\s+/g, " ").trim() ?? "";
  // By code point: cutting by code unit can split an emoji into a lone surrogate, which the server refuses.
  const chars = Array.from(line);
  if (chars.length <= AUTO_TITLE_LENGTH) return line;
  const cut = chars.slice(0, AUTO_TITLE_LENGTH).join("");
  const space = cut.lastIndexOf(" ");
  return `${(space > AUTO_TITLE_LENGTH / 2 ? cut.slice(0, space) : cut).trimEnd()}…`;
}
