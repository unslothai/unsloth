// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { arrangeActivity, chatToolActivity, toolLabel } from "../src/features/chat/lib/activity.ts";

const tool = (toolCallId: string, toolName: string, args: unknown, result?: unknown, isError?: boolean) => ({
  type: "tool-call",
  toolCallId,
  toolName,
  args,
  result,
  isError,
});

test("each tool call is one entry with a short detail; checklist updates are left to the Plan tab", () => {
  const messages = [
    { id: "m1", content: [{ type: "text", text: "hi" }, tool("c1", "web_search", { query: "llama sizes\nmore" }, "ok")] },
    { id: "m2", content: [tool("c2", "update_todos", { todos: [] }, "Task list updated"), tool("c3", "python", { code: "1/0" }, "Error: ZeroDivisionError")] },
  ];
  assert.deepEqual(chatToolActivity(messages), [
    { id: "m1:c1", messageId: "m1", tool: "web_search", detail: "llama sizes", state: "done" },
    { id: "m2:c3", messageId: "m2", tool: "python", detail: "1/0", state: "failed" },
  ]);
});

test("a call is running only while its turn streams; one left without a result afterwards is dropped", () => {
  const live = { id: "m3", content: [tool("c4", "terminal", { command: "ls" })] };
  assert.equal(chatToolActivity([live], live)[0]?.state, "running");
  const ended = { id: "m4", content: [tool("c5", "terminal", { command: "ls" })] };
  assert.deepEqual(chatToolActivity([ended]), []);
  assert.equal(chatToolActivity([{ id: "m5", content: [tool("c6", "x", {}, "r", true)] }])[0]?.state, "failed");
});

test("running work leads, finished work follows newest first, and cleared entries stay hidden", () => {
  const items = [
    { id: "a", state: "done" as const },
    { id: "b", state: "running" as const },
    { id: "c", state: "failed" as const },
    { id: "d", state: "done" as const },
  ];
  const { running, finished } = arrangeActivity(items, new Set(["a"]));
  assert.deepEqual(running.map((item) => item.id), ["b"]);
  assert.deepEqual(finished.map((item) => item.id), ["d", "c"]);
});

test("a tool id the next turn reuses is a new entry, so clearing the old one does not hide it", () => {
  const first = { id: "m1", content: [tool("call_0", "python", { code: "a" }, "ok")] };
  const second = { id: "m2", content: [tool("call_0", "python", { code: "b" }, "ok")] };
  const items = chatToolActivity([first, second]);
  assert.deepEqual(items.map((item) => item.id), ["m1:call_0", "m2:call_0"]);
  assert.deepEqual(arrangeActivity(items, new Set(["m1:call_0"])).finished.map((item) => item.detail), ["b"]);
});

test("entries read like the chat's tool cards", () => {
  assert.equal(toolLabel("web_search"), "Search");
  assert.equal(toolLabel("browser_click"), "Browser");
  assert.equal(toolLabel("mcp__files__read"), "files · read");
  assert.equal(toolLabel("something_new"), "something_new");
});
