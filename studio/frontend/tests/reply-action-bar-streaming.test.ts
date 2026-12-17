// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { isReplyStreaming } from "../src/components/assistant-ui/reply-action-bar-visibility.ts";

const running = { isRunning: true };
const idle = { isRunning: false };
const done = { type: "complete" };

test("an earlier reply keeps its bar while a new one streams", () => {
  assert.equal(isReplyStreaming({ thread: running, message: { isLast: false, status: done } }), false);
});

test("the reply being generated hides its bar", () => {
  assert.equal(isReplyStreaming({ thread: running, message: { isLast: true, status: { type: "running" } } }), true);
  assert.equal(isReplyStreaming({ thread: running, message: { isLast: false, status: { type: "running" } } }), true);
});

test("nothing hides once the thread is idle", () => {
  assert.equal(isReplyStreaming({ thread: idle, message: { isLast: true, status: done } }), false);
});

test("the reply bar hides per reply, not on the thread-wide running flag", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const start = thread.indexOf("const AssistantActionBar: FC = () => {");
  assert.notEqual(start, -1, "AssistantActionBar is gone; this test needs rewriting");
  const bar = thread.slice(start, thread.indexOf("\n};", start));
  const prop = bar.match(/hideWhenRunning=\{([^}]*)\}/);
  assert.ok(prop, "AssistantActionBar no longer sets hideWhenRunning; this test needs rewriting");
  assert.match(prop[1], /\bstreaming\b/);
  assert.match(bar, /useAuiState\(isReplyStreaming\)/);
});
