// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ApiMonitorEntry } from "../src/features/chat/types/api.ts";
import { replyView } from "../src/features/api-monitor/reply-view.ts";

import { readSrc } from "./helpers/kit.ts";

const PAGE = readSrc("features/api-monitor/api-monitor-page.tsx");
const LONG = "token ".repeat(400);

function row(over: Partial<ApiMonitorEntry>): ApiMonitorEntry {
  return {
    id: "r1",
    endpoint: "/v1/chat/completions",
    method: "POST",
    model: "m",
    via_api_key: true,
    prompt_preview: "",
    reply_preview: `${LONG.slice(0, 357)}...`,
    prompt_truncated: false,
    reply_truncated: true,
    status: "running",
    started_at: 1,
    updated_at: 2,
    ...over,
  } as ApiMonitorEntry;
}

test("a poll that outruns the detail keeps the streamed reply, not the row preview", () => {
  const detail = row({ reply: LONG, updated_at: 2 });
  const entry = row({ updated_at: 3 });
  assert.deepEqual(replyView(entry, detail), { reply: LONG, truncated: false });
  // The final poll flips the status before the finished detail lands.
  assert.deepEqual(replyView(row({ status: "completed", updated_at: 3 }), detail), {
    reply: LONG,
    truncated: false,
  });
});

test("a current detail wins and no detail falls back to the row preview", () => {
  const entry = row({});
  assert.deepEqual(replyView(entry, row({ reply: "full", updated_at: 2 })), {
    reply: "full",
    truncated: false,
  });
  assert.deepEqual(replyView(entry, undefined), {
    reply: entry.reply_preview,
    truncated: true,
  });
});

test("a stale finished detail never replaces a newer row", () => {
  const entry = row({ status: "error", updated_at: 3 });
  const stale = row({ status: "completed", reply: LONG, updated_at: 2 });
  assert.deepEqual(replyView(entry, stale), {
    reply: entry.reply_preview,
    truncated: true,
  });
});

test("the reply box follows a live stream through its own element ref", () => {
  // useSingleLine hands back a callback ref, which has no `.current` to scroll.
  assert.match(PAGE, /const box = useRef<HTMLPreElement \| null>\(null\);/);
  assert.match(PAGE, /box\.current = element;\s*measureRef\(element\);/);
  assert.match(PAGE, /const following = useRef\(Boolean\(live\)\);/);
  assert.match(
    PAGE,
    /if \(following\.current && box\.current\) \{\s*box\.current\.scrollTop = box\.current\.scrollHeight;/,
  );
  assert.match(PAGE, /following\.current = isFollowingTail\(event\.currentTarget\);/);
  assert.match(PAGE, /live=\{entry\.status === "running"\}/);
  assert.doesNotMatch(PAGE, /boxRef\.current/);
});
