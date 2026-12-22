// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { buildTimeline } from "../src/features/claw/chat/timeline.ts";
import type { ClawConversation, ClawJobDay } from "../src/features/claw/types.ts";
import { readSrc } from "./helpers/kit.ts";

const HOUR = 3_600_000;
const NOW = Date.UTC(2026, 11, 22, 12);
const chat = (id: string, hoursAgo: number, updated: number | null = null) =>
  ({
    thread_id: id,
    created_at: NOW - hoursAgo * HOUR,
    updated_at: updated === null ? null : NOW - updated * HOUR,
  }) as ClawConversation;
const jobDay = (slug: string, hoursAgo: number) => ({ slug, at: NOW - hoursAgo * HOUR }) as ClawJobDay;
const build = (rest: Partial<Parameters<typeof buildTimeline>[0]> = {}) =>
  buildTimeline({
    chats: [chat("now", 50, 1), chat("b", 5, 0), chat("c", 26)],
    current: "now",
    jobDays: [jobDay("news", 3), jobDay("news", 27), jobDay("news", 75)],
    moreChats: false,
    kind: "all",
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
  assert.deepEqual(build({ kind: "chats" }), [
    ["today", ["now", "b"]],
    ["yesterday", ["c"]],
  ]);
  assert.equal(build({ kind: "jobs" }).flatMap(([, ids]) => ids).length, 3);
});

test("job results older than the last chat loaded wait for the next page", () => {
  assert.deepEqual(build({ moreChats: true }).at(-1), ["yesterday", ["c"]]);
  assert.equal(build({ moreChats: true, kind: "jobs" }).length, 3);
});

test("what waits for an answer shows over every tab", () => {
  const panel = readSrc("features/claw/chat/claw-side-panel.tsx");
  assert.match(panel, /<NeedsYou \/>\s*<div className=\{cn\([^)]*\)\} data-claw-panel-scroll="">/);
  assert.match(panel, /VISIBLE_TABS[^=]*= \["activity", "library", "settings"\]/);
});
