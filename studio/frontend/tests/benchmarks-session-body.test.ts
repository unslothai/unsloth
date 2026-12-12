// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { sessionRequestBody } from "../src/features/benchmarks/lib/bench-math.ts";

const replay = { messages: [{ role: "user", content: "hi" }], rolling: true };
const extras = { thread_id: "t1", max_tokens: 512, enable_tools: true, rolling_context: true };

test("a session body carries chat's fields but not the history's rolling flag or the thread", () => {
  const body = sessionRequestBody({
    replay,
    extras,
    reasoning: { enable_thinking: false },
    permissionMode: "ask",
    seed: 7,
  });
  assert.deepEqual(body, {
    messages: replay.messages,
    enable_tools: true,
    rolling_context: true,
    enable_thinking: false,
    confirm_tool_calls: true,
    seed: 7,
  });
});

test("permission and seed follow chat's rules", () => {
  const base = { replay, extras, reasoning: {}, seed: null };
  assert.equal(sessionRequestBody({ ...base, permissionMode: "full" }).confirm_tool_calls, false);
  for (const mode of ["auto", "off"]) {
    assert.equal("confirm_tool_calls" in sessionRequestBody({ ...base, permissionMode: mode }), false);
  }
  assert.equal("seed" in sessionRequestBody({ ...base, permissionMode: "auto" }), false);
});
