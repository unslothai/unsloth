// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  anyRunGoesOn,
  isAsleep,
  sleepIsOver,
  wakeCheckDelay,
  sleepPresets,
  sleepSlotTime,
  sleepTimeSlots,
} from "../src/features/chat/utils/chat-sleep.ts";
import {
  applySidebarRowQuery,
  sidebarRowQuery,
} from "../src/features/chat/utils/sidebar-row-query.ts";

const local = (y: number, m: number, d: number, h = 0, min = 0) =>
  new Date(y, m - 1, d, h, min);

const shown = (now: Date) =>
  sleepPresets(now).map((preset) => [preset.id, new Date(preset.at).toString()]);

test("a morning offers every moment, soonest first", () => {
  // Wednesday 2 Dec 2026, 10:20
  assert.deepEqual(shown(local(2026, 12, 2, 10, 20)), [
    ["inHour", local(2026, 12, 2, 11, 20).toString()],
    ["inThreeHours", local(2026, 12, 2, 13, 20).toString()],
    ["thisEvening", local(2026, 12, 2, 18).toString()],
    ["tomorrow", local(2026, 12, 3, 9).toString()],
    ["nextWeek", local(2026, 12, 7, 9).toString()],
  ]);
});

test("this evening goes once three hours ahead reaches it", () => {
  const ids = (now: Date) => sleepPresets(now).map((preset) => preset.id);
  assert.ok(ids(local(2026, 12, 2, 14, 59)).includes("thisEvening"));
  assert.ok(!ids(local(2026, 12, 2, 15, 0)).includes("thisEvening"));
  // late enough to cross midnight: still ahead of now
  assert.equal(shown(local(2026, 12, 2, 23, 50))[1][1], local(2026, 12, 3, 2, 50).toString());
});

test("next week is the coming Monday, and is dropped when that is tomorrow", () => {
  // a Monday looks a full week ahead
  assert.equal(shown(local(2026, 12, 7, 8)).at(-1)![1], local(2026, 12, 14, 9).toString());
  // a Sunday: tomorrow morning already is Monday 9:00
  assert.equal(sleepPresets(local(2026, 12, 6, 8)).at(-1)!.id, "tomorrow");
});

test("tomorrow lands on 9:00 across a month and year end", () => {
  const tomorrow = sleepPresets(local(2026, 12, 31, 20)).find((preset) => preset.id === "tomorrow")!;
  assert.equal(new Date(tomorrow.at).toString(), local(2027, 1, 1, 9).toString());
});

test("the custom picker offers half hours, and today only those still ahead", () => {
  const now = local(2026, 12, 2, 22, 40);
  assert.deepEqual(sleepTimeSlots(local(2026, 12, 2), now), [23 * 60, 23 * 60 + 30]);
  assert.equal(sleepTimeSlots(local(2026, 12, 3), now).length, 48);
  assert.deepEqual(sleepTimeSlots(local(2026, 12, 2), local(2026, 12, 2, 23, 45)), []);
  assert.equal(sleepSlotTime(local(2026, 12, 3), 9 * 60), local(2026, 12, 3, 9).getTime());
});

test("a half hour the clocks skip is offered once", () => {
  const zone = process.env.TZ;
  process.env.TZ = "America/New_York";
  try {
    // 8 Mar 2026: 2:00 to 3:00 does not happen
    const day = local(2026, 3, 8);
    const times = sleepTimeSlots(day, local(2026, 3, 7)).map((slot) => sleepSlotTime(day, slot));
    assert.equal(new Set(times).size, times.length);
    assert.equal(times.length, 46);
  } finally {
    if (zone === undefined) delete process.env.TZ;
    else process.env.TZ = zone;
  }
});

test("asleep is a future time or any event", () => {
  assert.equal(isAsleep({}, 100), false);
  assert.equal(isAsleep({ sleepUntil: 100 }, 100), false);
  assert.equal(isAsleep({ sleepUntil: 101 }, 100), true);
  assert.equal(isAsleep({ sleepEvent: "run" }, 100), true);
});

test("sleeping rows are read again at the next wake, or shortly when one is overdue", () => {
  assert.equal(wakeCheckDelay([{ sleepUntil: 300 }, { sleepUntil: 200 }, { sleepEvent: "run" }], 100), 350);
  assert.equal(wakeCheckDelay([{ sleepEvent: "run" }], 100), null);
  // still asleep past its time: the server's clock is behind
  assert.equal(wakeCheckDelay([{ sleepUntil: 50 }, { sleepUntil: 90_000_000 }], 100), 15_000);
  // a wake further off than a timer can hold is checked again when the timer ends
  assert.equal(wakeCheckDelay([{ sleepUntil: 2 ** 40 }], 100), 2 ** 31 - 1);
});

test("the client-side list filters sleeping rows as the server does", () => {
  const future = Date.now() + 60_000;
  const rows = [
    { id: "awake" },
    { id: "timed", sleepUntil: future },
    { id: "woken", sleepUntil: Date.now() - 1 },
    { id: "event", sleepEvent: "run" },
  ];
  const ids = (query: Parameters<typeof sidebarRowQuery>[0]) =>
    applySidebarRowQuery(rows, sidebarRowQuery(query)).map((row) => row.id);
  assert.deepEqual(ids({}), ["awake", "woken"]);
  assert.deepEqual(ids({ sleeping: true }), ["timed", "event"]);
  assert.deepEqual(ids({ includeIds: ["timed", "awake"] }), ["awake"]);
  assert.deepEqual(ids({ archived: true }), ["awake", "timed", "woken", "event"]);
});

test("a sleep is over once its time passes, even on a row read while it slept", () => {
  assert.equal(sleepIsOver({ wokeAt: 50 }, 100), true);
  // a chat in a closed folder is only loaded by the Sleeping list, which drops it at its time
  assert.equal(sleepIsOver({ sleepUntil: 100 }, 100), true);
  assert.equal(sleepIsOver({ sleepUntil: 101 }, 100), false);
  assert.equal(sleepIsOver({ sleepEvent: "run" }, 100), false);
  assert.equal(sleepIsOver({}, 100), false);
});

test("a chat sleeping until it finishes stays asleep while its Deep Research runs", async () => {
  const ask = (chat: string[], research: string[]) => ({
    chatRuns: async (id: string) => (chat.includes(id) ? [{}] : []),
    research: async (id: string) => ({ activeRun: research.includes(id) ? {} : null }),
  });
  assert.equal(await anyRunGoesOn(["a"], ask([], ["a"])), true);
  assert.equal(await anyRunGoesOn(["a"], ask(["a"], [])), true);
  assert.equal(await anyRunGoesOn(["a", "b"], ask([], ["b"])), true);
  assert.equal(await anyRunGoesOn(["a"], ask([], [])), false);
});
