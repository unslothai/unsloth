// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { buildTimeline, chatStatus, jobDayStatus } from "../src/features/claw/chat/timeline.ts";
import type { ClawConversation, ClawJobDay } from "../src/features/claw/types.ts";
import { readSrc } from "./helpers/kit.ts";

const HOUR = 3_600_000;
const NOW = Date.UTC(2026, 11, 22, 12);
const chat = (id: string, hoursAgo: number, updated: number | null = null) =>
  ({
    thread_id: id,
    created_at: NOW - hoursAgo * HOUR,
    updated_at: updated === null ? null : NOW - updated * HOUR,
    opening: "hi",
  }) as ClawConversation;
const jobDay = (slug: string, hoursAgo: number, status = "succeeded") =>
  ({ slug, at: NOW - hoursAgo * HOUR, last: { status, thread_id: `${slug}-${hoursAgo}` } }) as ClawJobDay;
const live = (working: string[] = [], waiting: string[] = []) => ({ working: new Set(working), waiting: new Set(waiting) });
const build = (rest: Partial<Parameters<typeof buildTimeline>[0]> = {}) =>
  buildTimeline({
    chats: [chat("now", 50, 1), chat("b", 5, 0), chat("c", 26)],
    current: "now",
    jobDays: [jobDay("news", 3), jobDay("news", 27), jobDay("news", 75)],
    moreChats: false,
    filter: { status: null, hideScheduled: false },
    live: live(),
    zone: "UTC",
    locale: "en",
    now: NOW,
    ...rest,
  }).map((day) => [day.near ?? day.label, day.items.map((item) => ("chat" in item ? item.chat.thread_id : item.jobDay.slug))]);

test("chats and job results share one list by day, the current chat by its last message", () => {
  assert.deepEqual(build(), [
    ["today", ["now", "news", "b"]],
    ["yesterday", ["c", "news"]],
    ["Saturday, December 19", ["news"]],
  ]);
  assert.deepEqual(build({ filter: { status: null, hideScheduled: true } }), [
    ["today", ["now", "b"]],
    ["yesterday", ["c"]],
  ]);
});

test("job results older than the last chat loaded wait for the next page", () => {
  assert.deepEqual(build({ moreChats: true }).at(-1), ["yesterday", ["c"]]);
});

test("each status shows its own chats and job results", () => {
  const jobDays = [jobDay("run", 1, "running"), jobDay("news", 3), jobDay("news", 27, "failed"), jobDay("bad", 4, "failed"), jobDay("ask", 5)];
  const only = (status: "progress" | "attention" | "completed", hideScheduled = false) =>
    build({ jobDays, live: live(["now"], ["ask-5", "c"]), filter: { status, hideScheduled } }).flatMap(([, ids]) => ids);
  assert.deepEqual(only("progress"), ["now", "run"]);
  assert.deepEqual(only("attention"), ["bad", "ask", "c"]);
  assert.deepEqual(only("completed"), ["news", "b"]);
  assert.deepEqual(only("attention", true), ["c"]);
});

test("waiting comes before working, and an empty chat has no status", () => {
  assert.equal(chatStatus(chat("a", 1), live(["a"], ["a"])), "attention");
  assert.equal(chatStatus({ ...chat("a", 1), opening: null, titled: false }, live()), null);
  assert.equal(jobDayStatus(jobDay("x", 1, "running"), true, live([], ["x-1"])), "attention");
});
