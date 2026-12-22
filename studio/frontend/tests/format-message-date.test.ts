// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { formatFullMessageDate, formatMessageDate } = await import("../src/lib/format-message-date.ts");

const { setTimeFormat } = await import("../src/lib/time-format.ts");

installLocalStorageFake();
test.beforeEach(() => setTimeFormat("12h"));

const now = new Date(2026, 8, 25, 12, 0).getTime();
const labels = {
  today: (time: string) => `Today, ${time}`,
  yesterday: (time: string) => `Yesterday, ${time}`,
};
const at = (...parts: [number, number, number, number, number]) =>
  formatMessageDate(new Date(...parts).getTime(), now, "en", labels);

test("today and yesterday go by calendar day, not elapsed time", () => {
  assert.match(at(2026, 8, 25, 4, 45), /^Today, 4:45\s?AM$/);
  assert.match(at(2026, 8, 25, 0, 0), /^Today, 12:00\s?AM$/);
  assert.match(at(2026, 8, 24, 23, 59), /^Yesterday, 11:59\s?PM$/);
  assert.match(at(2026, 8, 24, 0, 1), /^Yesterday, 12:01\s?AM$/);
});

test("older messages show the date, with the year only when it differs", () => {
  assert.match(at(2026, 8, 23, 21, 12), /^Sep 23, 9:12\s?PM$/);
  assert.match(at(2025, 8, 13, 21, 12), /2025/);
  const jan1 = new Date(2027, 0, 1, 9, 0).getTime();
  assert.match(
    formatMessageDate(new Date(2026, 11, 31, 22, 0).getTime(), jan1, "en", labels),
    /^Yesterday, 10:00\s?PM$/,
  );
});

// Node re-reads TZ on assignment, so one process can format under several zones.
function inZone<T>(timeZone: string, run: () => T): T {
  const previous = process.env.TZ;
  process.env.TZ = timeZone;
  try {
    return run();
  } finally {
    if (previous === undefined) {
      delete process.env.TZ;
    } else {
      process.env.TZ = previous;
    }
  }
}

const instant = Date.UTC(2026, 10, 30, 1, 21, 5);

test("the full date shows local time with the zone, so a UTC browser is obvious", () => {
  assert.match(
    inZone("UTC", () => formatFullMessageDate(instant, "en")),
    /^Monday, November 30, 2026 at 1:21\sAM UTC$/,
  );
  assert.match(
    inZone("Asia/Kuala_Lumpur", () => formatFullMessageDate(instant, "en")),
    /^Monday, November 30, 2026 at 9:21\sAM GMT\+8$/,
  );
  assert.match(
    inZone("America/New_York", () => formatFullMessageDate(instant, "en")),
    /^Sunday, November 29, 2026 at 8:21\sPM EST$/,
  );
});

test("the 24-hour preference applies to full and inline message times", () => {
  setTimeFormat("24h");
  inZone("UTC", () => {
    assert.equal(formatFullMessageDate(instant, "en"), "Monday, November 30, 2026 at 01:21 UTC");
    assert.equal(formatMessageDate(instant, instant, "en", labels), "Today, 01:21");
  });
  assert.match(
    inZone("Europe/Berlin", () => formatFullMessageDate(instant, "de")),
    /^Montag, 30\. November 2026 um 02:21 MEZ$/,
  );
});

test("the full date matches dateStyle full, adding only seconds when asked and the zone", () => {
  inZone("Asia/Kuala_Lumpur", () => {
    const full = new Date(instant).toLocaleString("en", {
      dateStyle: "full",
      timeStyle: "short",
      hourCycle: "h12",
    });
    assert.equal(formatFullMessageDate(instant, "en"), `${full} GMT+8`);
    assert.match(
      formatFullMessageDate(instant, "en", { seconds: true }),
      /^Monday, November 30, 2026 at 9:21:05\sAM GMT\+8$/,
    );
  });
});

test("the short stamp stays local time without a zone", () => {
  const stamp = inZone("Asia/Kuala_Lumpur", () =>
    formatMessageDate(instant, instant, "en", labels),
  );
  assert.match(stamp, /^Today, 9:21\s?AM$/);
});
