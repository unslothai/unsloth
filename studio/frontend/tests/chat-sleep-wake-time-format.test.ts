// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { formatWakeTime } from "../src/features/chat/utils/chat-sleep.ts";

const HOUR = 3_600_000;
const time = {
  hour: "numeric",
  minute: "2-digit",
  calendar: "gregory",
} as const;

test("a wake time reads as before for today, this week and later, per locale", () => {
  const now = new Date(2026, 4, 12, 9, 30).getTime();
  const cases: [number, Intl.DateTimeFormatOptions][] = [
    [now + 2 * HOUR, time],
    [now + 50 * HOUR, { weekday: "short", ...time }],
    [now + 30 * 24 * HOUR, { month: "short", day: "numeric", ...time }],
  ];
  for (const locale of ["en-US", "de-DE", "ja-JP", undefined]) {
    for (const [at, options] of cases) {
      const want = new Intl.DateTimeFormat(locale, options).format(
        new Date(at),
      );
      // Twice: the second call answers from the cached formatter.
      assert.equal(formatWakeTime(at, now, locale), want);
      assert.equal(formatWakeTime(at, now, locale), want);
    }
  }
});

test("a wake time follows a time zone change while Studio is open", () => {
  const saved = process.env.TZ;
  try {
    const at = Date.UTC(2026, 4, 13, 16, 0);
    const now = at - 20 * HOUR;
    process.env.TZ = "UTC";
    const utc = formatWakeTime(at, now, "en-US");
    process.env.TZ = "America/Los_Angeles";
    const la = formatWakeTime(at, now, "en-US");
    assert.equal(
      la,
      new Intl.DateTimeFormat("en-US", { weekday: "short", ...time }).format(
        new Date(at),
      ),
    );
    assert.notEqual(la, utc);
  } finally {
    if (saved === undefined) delete process.env.TZ;
    else process.env.TZ = saved;
  }
});
