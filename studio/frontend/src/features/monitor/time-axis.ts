// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const DAY_MS = 86_400_000;
const MIN_SPAN_MS = 15_000;

export function isLongRange(windowMs: number): boolean {
  return windowMs >= DAY_MS;
}

export function chartSpanMs(
  times: readonly number[],
  windowMs: number,
): number {
  if (times.length === 0 || isLongRange(windowMs)) {
    return windowMs;
  }
  return Math.min(
    windowMs,
    Math.max(MIN_SPAN_MS, times[times.length - 1] - times[0]),
  );
}

export function axisTimes(end: number, windowMs: number): number[] {
  return isLongRange(windowMs) ? [end - windowMs, end - windowMs / 2, end] : [];
}
