// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";
import { savedSystemLanguages } from "../i18n/system-languages.ts";
import { visibleInterval } from "./visible-interval.ts";

export const TIME_FORMAT_STORAGE_KEY = "unsloth_time_format";
export const TIME_ZONE_STORAGE_KEY = "unsloth_time_zone";

export type TimeFormat = "system" | "12h" | "24h";

const listeners = new Set<() => void>();

function isTimeFormat(value: unknown): value is TimeFormat {
  return value === "system" || value === "12h" || value === "24h";
}

export function getTimeFormat(): TimeFormat {
  try {
    const stored = localStorage.getItem(TIME_FORMAT_STORAGE_KEY);
    return isTimeFormat(stored) ? stored : "system";
  } catch {
    return "system";
  }
}

export function setTimeFormat(next: TimeFormat): void {
  try {
    if (next === "system") {
      localStorage.removeItem(TIME_FORMAT_STORAGE_KEY);
    } else {
      localStorage.setItem(TIME_FORMAT_STORAGE_KEY, next);
    }
  } catch {
    // no storage
  }
  notify();
}

export function isTimeZone(value: unknown): value is string {
  if (typeof value !== "string" || !value) {
    return false;
  }
  try {
    new Intl.DateTimeFormat(undefined, { timeZone: value });
    return true;
  } catch {
    return false;
  }
}

let checkedZone:
  | { stored: string | null; zone: string | undefined }
  | undefined;

export function getTimeZone(): string | undefined {
  let stored: string | null = null;
  try {
    stored = localStorage.getItem(TIME_ZONE_STORAGE_KEY);
  } catch {
    // no storage
  }
  if (checkedZone?.stored !== stored) {
    checkedZone = { stored, zone: isTimeZone(stored) ? stored : undefined };
  }
  return checkedZone.zone;
}

export function setTimeZone(next: string | undefined): void {
  try {
    if (isTimeZone(next)) {
      localStorage.setItem(TIME_ZONE_STORAGE_KEY, next);
    } else {
      localStorage.removeItem(TIME_ZONE_STORAGE_KEY);
    }
  } catch {
    // no storage
  }
  notify();
}

function notify(): void {
  for (const listener of listeners) {
    listener();
  }
  if (dayListeners.size > 0) {
    checkDayRollover();
  }
}

const DAY_ROLLOVER_POLL_MS = 30_000;
const dayListeners = new Set<() => void>();
let trackedDay = "";
let stopDayWatcher: (() => void) | undefined;

/** Changes when a card's date may read differently: at midnight or in another time zone. */
export function currentDay(now: number = Date.now()): string {
  return `${displayDay(now).toDateString()} ${new Date(now).getTimezoneOffset()}`;
}

function getCurrentDay(): string {
  return currentDay();
}

function checkDayRollover(): void {
  const next = currentDay();
  if (next === trackedDay) {
    return;
  }
  trackedDay = next;
  for (const listener of dayListeners) {
    listener();
  }
}

export function subscribeCurrentDay(listener: () => void): () => void {
  if (dayListeners.size === 0) {
    trackedDay = currentDay();
    if (typeof window !== "undefined" && typeof document !== "undefined") {
      stopDayWatcher = visibleInterval(checkDayRollover, DAY_ROLLOVER_POLL_MS);
    }
  }
  dayListeners.add(listener);
  return () => {
    dayListeners.delete(listener);
    if (dayListeners.size === 0) {
      stopDayWatcher?.();
      stopDayWatcher = undefined;
    }
  };
}

const subscribeNever = () => () => {};
const emptyDay = () => "";

export function useCurrentDay(enabled = true): string {
  return useSyncExternalStore(
    enabled ? subscribeCurrentDay : subscribeNever,
    enabled ? getCurrentDay : emptyDay,
    enabled ? getCurrentDay : emptyDay,
  );
}

export function subscribeTimeFormat(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useTimeZone(): string | undefined {
  return useSyncExternalStore(subscribeTimeFormat, getTimeZone, getTimeZone);
}

export function useTimeFormat(): TimeFormat {
  // Zone changes redraw clocks too.
  useTimeZone();
  return useSyncExternalStore(subscribeTimeFormat, getTimeFormat, getTimeFormat);
}

export function watchTimeFormat(win: Window): void {
  win.addEventListener("storage", (event) => {
    if (
      event.key === TIME_FORMAT_STORAGE_KEY ||
      event.key === TIME_ZONE_STORAGE_KEY ||
      event.key === null
    ) {
      notify();
    }
  });
}

type HourCycle = "h12" | "h23";

const language = (tag: string) => tag.split("-")[0].toLowerCase();

let browserClock: { language: string; hourCycle: HourCycle } | null | undefined;

function getBrowserClock(): { language: string; hourCycle: HourCycle } | null {
  if (browserClock === undefined) {
    try {
      const browser = new Intl.DateTimeFormat(savedSystemLanguages()?.[0], {
        hour: "numeric",
      }).resolvedOptions();
      browserClock = {
        language: language(browser.locale),
        hourCycle:
          browser.hourCycle === "h11" || browser.hourCycle === "h12"
            ? "h12"
            : "h23",
      };
    } catch {
      browserClock = null;
    }
  }
  return browserClock;
}

// UI locale lacks a region, so a shared language takes the browser's clock.
function systemHourCycle(locale: string | undefined): HourCycle | undefined {
  if (!locale) {
    return undefined;
  }
  const browser = getBrowserClock();
  if (!browser || browser.language !== language(locale)) {
    return undefined;
  }
  return browser.hourCycle;
}

export function withTimeFormat(
  options: Intl.DateTimeFormatOptions = {},
  locale?: string,
): Intl.DateTimeFormatOptions {
  const format = getTimeFormat();
  const hourCycle =
    format === "12h"
      ? "h12"
      : format === "24h"
        ? "h23"
        : systemHourCycle(locale);
  const zone = options.timeZone === undefined ? getTimeZone() : undefined;
  const zoned = zone ? { ...options, timeZone: zone } : options;
  if (!hourCycle) {
    return zoned;
  }
  // hour12 would outrank hourCycle.
  const { hour12: _hour12, ...rest } = zoned;
  return { ...rest, hourCycle };
}

export function browserTimeZone(): string {
  try {
    return new Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  } catch {
    return "UTC";
  }
}

export interface TimeZoneChoice {
  id: string;
  label: string;
  offset: string;
}

export function timeZoneChoices(
  extra: (string | undefined)[] = [],
  now: number = Date.now(),
): TimeZoneChoice[] {
  let ids: string[] = [];
  try {
    ids = Intl.supportedValuesOf("timeZone");
  } catch {
    // older webview: only zones below
  }
  const all = new Set([...ids, "UTC", ...extra.filter(isTimeZone)]);
  return [...all].sort().map((id) => {
    let offset = "";
    try {
      offset =
        new Intl.DateTimeFormat("en", {
          timeZone: id,
          timeZoneName: "shortOffset",
        })
          .formatToParts(now)
          .find((part) => part.type === "timeZoneName")?.value ?? "";
    } catch {
      // no shortOffset support
    }
    return { id, label: id.replaceAll("_", " "), offset };
  });
}

const dayParts = new Map<string, Intl.DateTimeFormat>();

/** Local noon of ms's day in chosen zone; for day math only. */
export function displayDay(ms: number): Date {
  const zone = getTimeZone();
  if (!(zone && Number.isFinite(ms))) {
    return new Date(ms);
  }
  let format = dayParts.get(zone);
  if (!format) {
    format = new Intl.DateTimeFormat("en-US", {
      timeZone: zone,
      calendar: "gregory",
      numberingSystem: "latn",
      year: "numeric",
      month: "numeric",
      day: "numeric",
    });
    dayParts.set(zone, format);
  }
  const part = Object.fromEntries(
    format.formatToParts(ms).map(({ type, value }) => [type, Number(value)]),
  );
  return new Date(part.year, part.month - 1, part.day, 12);
}
