// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as ChatSession from "../src/features/benchmarks/api/chat-session.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import * as parser from "../src/features/chat/utils/parse-assistant-content.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { sessionRequestBody } = math;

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

test("a replayed reply splits <think> markup out of the text and keeps the streamed order", () => {
  const { assistantMessage } = loadWithStubs<typeof ChatSession>(
    new URL("../src/features/benchmarks/api/chat-session.ts", import.meta.url),
    {
      "@/features/chat": parser,
      "@/features/chat/types/runtime": {},
      "../lib/bench-math": math,
    },
  );
  const message = assistantMessage("a", [
    { type: "text", text: "<think>Use python.</think>Let me check." },
    { type: "tool-call", call: { id: "c", name: "python", args: {}, argsText: "{}", result: "1" } },
    { type: "text", text: "It is 1." },
  ]);
  assert.deepEqual(message.content, [
    { type: "reasoning", text: "Use python." },
    { type: "text", text: "Let me check." },
    { type: "tool-call", toolCallId: "c", toolName: "python", args: {}, argsText: "{}", result: "1" },
    { type: "text", text: "It is 1." },
  ]);
});
