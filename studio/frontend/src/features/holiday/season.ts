// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Christmas runs 1 Dec to 6 Jan, winter from 7 Jan to the end of February; local time. */
export type HolidayPhase = "christmas" | "winter";

// Dev builds only: forces a phase so both can be checked outside the season.
export const HOLIDAY_PREVIEW_KEY = "unsloth_holiday_preview";

function previewPhase(): HolidayPhase | null | undefined {
  if (!import.meta.env?.DEV) {
    return undefined;
  }
  try {
    const v = localStorage.getItem(HOLIDAY_PREVIEW_KEY);
    if (v === "christmas" || v === "winter") {
      return v;
    }
    if (v === "off") {
      return null;
    }
  } catch {
    // Blocked storage: fall through to the calendar.
  }
  return undefined;
}

export function phaseOn(now: Date): HolidayPhase | null {
  const m = now.getMonth();
  const d = now.getDate();
  if (m === 11 || (m === 0 && d <= 6)) {
    return "christmas";
  }
  if (m === 0 || m === 1) {
    return "winter";
  }
  return null;
}

export function holidayPhase(now: Date = new Date()): HolidayPhase | null {
  const forced = previewPhase();
  return forced === undefined ? phaseOn(now) : forced;
}

/** One id per season, named for the year it starts in, so "Remove now" lasts until next December. */
export function seasonId(now: Date = new Date()): string {
  return String(
    now.getMonth() === 11 ? now.getFullYear() : now.getFullYear() - 1,
  );
}

/** Milliseconds to the next phase boundary (1 Dec, 7 Jan or 1 Mar). */
export function msUntilPhaseChange(now: Date = new Date()): number {
  const y = now.getFullYear();
  const bounds = [
    new Date(y, 0, 7),
    new Date(y, 2, 1),
    new Date(y, 11, 1),
    new Date(y + 1, 0, 7),
  ];
  const next = bounds.find((b) => b.getTime() > now.getTime()) ?? bounds[3];
  return next.getTime() - now.getTime();
}
