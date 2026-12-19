// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { SIDE_CHAT_SYSTEM, sideChatHistory, sideChatMessages } from "../src/features/chat/lib/side-chat.ts";

const text = (role: string, value: string) => ({ role, content: [{ type: "text", text: value }] });

test("the side chat reads the chat's text, newest first within its budget, starting on a user turn", () => {
  const messages = [
    text("user", "first question"),
    text("assistant", "first answer"),
    { role: "assistant", content: [{ type: "tool-call", toolName: "python", args: {} }] },
    text("user", "second question"),
    text("assistant", "second answer"),
  ];
  assert.deepEqual(sideChatHistory(messages), [
    { role: "user", content: "first question" },
    { role: "assistant", content: "first answer" },
    { role: "user", content: "second question" },
    { role: "assistant", content: "second answer" },
  ]);
  // A budget that cuts after an assistant turn drops it, so the user speaks first.
  assert.deepEqual(sideChatHistory(messages, "second question".length + "second answer".length + 5), [
    { role: "user", content: "second question" },
    { role: "assistant", content: "second answer" },
  ]);
  assert.deepEqual(sideChatHistory(messages, "second answer".length), []);
});

test("side questions follow the chat and earlier side answers, alternating roles", () => {
  const history = [
    { role: "user" as const, content: "Plan a trip" },
    { role: "assistant" as const, content: "Day 1: Rome" },
    // The main chat's next turn has not been answered yet.
    { role: "user" as const, content: "Add Florence" },
  ];
  const turns = [
    { id: "a", question: "Is Rome far from Florence?", answer: "About 1.5 hours by train." },
    { id: "b", question: "Failed one", answer: "", error: "x" },
  ];
  assert.deepEqual(sideChatMessages(history, turns, "And Venice?"), [
    { role: "system", content: SIDE_CHAT_SYSTEM },
    { role: "user", content: "Plan a trip" },
    { role: "assistant", content: "Day 1: Rome" },
    { role: "user", content: "Add Florence\n\nIs Rome far from Florence?" },
    { role: "assistant", content: "About 1.5 hours by train." },
    { role: "user", content: "And Venice?" },
  ]);
  assert.equal(history[2].content, "Add Florence");
});

test("a side question never runs tools or touches the main chat's compaction", () => {
  const panel = readFileSync(new URL("../src/features/chat/components/side-chat.tsx", import.meta.url), "utf8");
  assert.match(panel, /enable_tools: false,\s*tool_choice: "none",\s*enabled_tools: \[\],/);
  assert.doesNotMatch(panel, /^\s*thread_id:/m);
  assert.match(panel, /localCompactionFields\(state, true\)/);
});
