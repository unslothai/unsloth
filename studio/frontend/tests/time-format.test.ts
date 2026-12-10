// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  TIME_FORMAT_STORAGE_KEY,
  TIME_ZONE_STORAGE_KEY,
  displayDay,
  getTimeFormat,
  getTimeZone,
  setTimeFormat,
  setTimeZone,
  timeZoneChoices,
  withTimeFormat,
} from "../src/lib/time-format.ts";
import {
  formatFullMessageDate,
  formatMessageDate,
} from "../src/lib/format-message-date.ts";
import { formatActivityTime, formatCardTime } from "../src/features/library/format.ts";
import { dateBucket } from "../src/features/library/chats/model.ts";

const store = new Map<string, string>();
(globalThis as { localStorage?: unknown }).localStorage = {
  getItem: (key: string) => store.get(key) ?? null,
  setItem: (key: string, value: string) => {
    store.set(key, value);
  },
  removeItem: (key: string) => {
    store.delete(key);
  },
};

const at = new Date(2026, 8, 25, 21, 5);
const labels = {
  today: (time: string) => time,
  yesterday: (time: string) => time,
};
const browser = new Intl.DateTimeFormat(undefined, {
  hour: "numeric",
}).resolvedOptions();
const browserLanguage = browser.locale.split("-")[0];
const otherLanguage = browserLanguage === "de" ? "fr" : "de";

test.afterEach(() => store.clear());

test("an explicit 12- or 24-hour choice applies in every language", () => {
  setTimeFormat("24h");
  assert.equal(
    formatMessageDate(at.getTime(), at.getTime(), "en", labels),
    "21:05",
  );
  setTimeFormat("12h");
  assert.equal(
    formatMessageDate(at.getTime(), at.getTime(), "de", labels),
    "9:05 PM",
  );
});

test("system default follows the browser's clock when the app speaks its language", () => {
  const expected =
    browser.hourCycle === "h11" || browser.hourCycle === "h12" ? "h12" : "h23";
  assert.equal(
    withTimeFormat({ hour: "numeric" }, browserLanguage).hourCycle,
    expected,
  );
});

test("system default leaves another language's own clock alone", () => {
  const options = { hour: "numeric", minute: "2-digit" } as const;
  assert.deepEqual(withTimeFormat(options, otherLanguage), options);
  assert.deepEqual(withTimeFormat(options), options);
});

test("hour12 cannot outrank the chosen clock", () => {
  setTimeFormat("24h");
  assert.deepEqual(withTimeFormat({ hour: "numeric", hour12: true }), {
    hour: "numeric",
    hourCycle: "h23",
  });
});

test("system default is stored as no value, and junk reads as system", () => {
  setTimeFormat("24h");
  assert.equal(store.get(TIME_FORMAT_STORAGE_KEY), "24h");
  setTimeFormat("system");
  assert.equal(store.has(TIME_FORMAT_STORAGE_KEY), false);
  store.set(TIME_FORMAT_STORAGE_KEY, "36h");
  assert.equal(getTimeFormat(), "system");
});

// Node re-reads TZ on assignment: the "browser" zone for one call.
function browserIn<T>(timeZone: string, run: () => T): T {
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

const dayLabels = {
  today: (time: string) => `Today, ${time}`,
  yesterday: (time: string) => `Yesterday, ${time}`,
};

test("a chosen zone is shown instead of the one the browser reports", () => {
  setTimeFormat("12h");
  setTimeZone("Asia/Kuala_Lumpur");
  const instant = Date.UTC(2026, 10, 30, 1, 21, 5);
  browserIn("UTC", () => {
    assert.match(
      formatFullMessageDate(instant, "en"),
      /^Monday, November 30, 2026 at 9:21\sAM GMT\+8$/,
    );
    assert.match(
      formatMessageDate(instant, instant, "en", dayLabels),
      /^Today, 9:21\sAM$/,
    );
  });
  setTimeZone(undefined);
  browserIn("UTC", () => {
    assert.match(formatFullMessageDate(instant, "en"), /at 1:21\sAM UTC$/);
  });
});

test("today and yesterday are the chosen zone's calendar days", () => {
  setTimeFormat("24h");
  setTimeZone("Asia/Kuala_Lumpur");
  const sent = Date.UTC(2026, 10, 30, 15, 0);
  const now = Date.UTC(2026, 10, 30, 17, 0);
  browserIn("UTC", () => {
    assert.equal(
      formatMessageDate(sent, now, "en", dayLabels),
      "Yesterday, 23:00",
    );
    assert.equal(
      formatMessageDate(sent, sent, "en", dayLabels),
      "Today, 23:00",
    );
  });
  // Dec 31 16:30 UTC is already Jan 1 in the chosen zone.
  const newYear = Date.UTC(2026, 11, 31, 16, 30);
  const later = Date.UTC(2027, 0, 5, 12, 0);
  browserIn("UTC", () => {
    assert.equal(
      formatMessageDate(newYear, later, "en", dayLabels),
      "Jan 1, 00:30",
    );
    assert.equal(displayDay(newYear).getFullYear(), 2027);
  });
  setTimeZone(undefined);
  browserIn("UTC", () => {
    assert.equal(formatMessageDate(sent, now, "en", dayLabels), "Today, 15:00");
    assert.equal(displayDay(newYear).getFullYear(), 2026);
  });
});

test("a caller's own zone outranks the chosen one", () => {
  setTimeZone("Asia/Kuala_Lumpur");
  assert.deepEqual(withTimeFormat({ hour: "numeric", timeZone: "UTC" }), {
    hour: "numeric",
    timeZone: "UTC",
  });
  assert.deepEqual(withTimeFormat({ hour: "numeric" }), {
    hour: "numeric",
    timeZone: "Asia/Kuala_Lumpur",
  });
});

test("the browser's zone is stored as no value, and an unknown zone reads as the browser's", () => {
  setTimeZone("Europe/Berlin");
  assert.equal(store.get(TIME_ZONE_STORAGE_KEY), "Europe/Berlin");
  assert.equal(getTimeZone(), "Europe/Berlin");
  setTimeZone(undefined);
  assert.equal(store.has(TIME_ZONE_STORAGE_KEY), false);
  setTimeZone("Mars/Olympus_Mons");
  assert.equal(store.has(TIME_ZONE_STORAGE_KEY), false);
  store.set(TIME_ZONE_STORAGE_KEY, "Mars/Olympus_Mons");
  assert.equal(getTimeZone(), undefined);
  assert.deepEqual(withTimeFormat({ hour: "numeric" }), { hour: "numeric" });
});

test("the zone list offers UTC and the current choice with today's offset", () => {
  const winter = Date.UTC(2026, 0, 15);
  const zones = timeZoneChoices(
    ["Asia/Kuala_Lumpur", undefined, "Mars/Olympus_Mons"],
    winter,
  );
  const byId = new Map(zones.map((zone) => [zone.id, zone]));
  assert.deepEqual(byId.get("Asia/Kuala_Lumpur"), {
    id: "Asia/Kuala_Lumpur",
    label: "Asia/Kuala Lumpur",
    offset: "GMT+8",
  });
  assert.match(byId.get("UTC")?.offset ?? "", /^GMT(\+0)?$/);
  assert.equal(byId.has("Mars/Olympus_Mons"), false);
  assert.equal(byId.get("America/New_York")?.offset, "GMT-5");
  const summer = timeZoneChoices([], Date.UTC(2026, 6, 15));
  assert.equal(
    summer.find((zone) => zone.id === "America/New_York")?.offset,
    "GMT-4",
  );
  assert.equal(new Set(zones.map((zone) => zone.id)).size, zones.length);
});

test("library cards and day buckets use the chosen zone's calendar", () => {
  setTimeFormat("24h");
  setTimeZone("Asia/Kuala_Lumpur");
  const sent = Date.UTC(2026, 11, 7, 0, 30);
  const now = Date.UTC(2026, 11, 7, 17, 0);
  const newYear = Date.UTC(2026, 11, 31, 16, 30);
  browserIn("UTC", () => {
    assert.equal(formatMessageDate(sent, now, "en", dayLabels), "Yesterday, 08:30");
    assert.equal(formatCardTime(sent, "en", now), "Yesterday");
    assert.equal(dateBucket(sent, now).kind, "yesterday");
    assert.equal(formatCardTime(newYear, "en", Date.UTC(2027, 1, 20)), "Jan 1");
  });
  const realNow = Date.now;
  Date.now = () => Date.UTC(2026, 11, 8, 15, 0);
  try {
    browserIn("UTC", () => {
      const t = (key: string) => key;
      assert.equal(formatActivityTime(Date.UTC(2026, 11, 6, 20, 0), "en", t), "yesterday");
    });
  } finally {
    Date.now = realNow;
  }
  setTimeZone(undefined);
  browserIn("UTC", () => {
    assert.equal(formatCardTime(sent, "en", now), "00:30");
    assert.equal(dateBucket(sent, now).kind, "today");
  });
});

test("system default keeps the system clock behind a Windows spell check language", async () => {
  // en-US Intl defaults (from --lang) on an en-GB system: the saved language decides.
  store.set("unsloth_system_languages", '["en-GB"]');
  // A fresh copy: the clock is resolved once per module.
  const url = new URL("../src/lib/time-format.ts?saved", import.meta.url);
  const fresh = (await import(url.href)) as typeof import(
    "../src/lib/time-format.ts"
  );
  assert.equal(fresh.withTimeFormat({ hour: "numeric" }, "en").hourCycle, "h23");
});
