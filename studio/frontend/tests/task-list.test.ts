// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  latestTaskList,
  parseTaskList,
  taskListTools,
  taskProgress,
} from "../src/features/chat/lib/task-list.ts";

const call = (todos: unknown, result?: unknown) => ({ type: "tool-call", toolName: "update_todos", args: { todos }, result });
const message = (...content: unknown[]) => ({ content });

test("the chat shows the latest accepted list, skipping calls the tool rejected", () => {
  const first = [{ step: "Plan", status: "completed" }, { step: "Build", status: "in_progress" }];
  const second = [{ step: "Plan", status: "completed" }, { step: "Build", status: "completed" }];
  const messages = [
    message({ type: "text", text: "hi" }),
    message(call(first, "Task list updated: 1 of 2 done.")),
    message(call(second, "Task list updated: 2 of 2 done."), call([{ step: "x", status: "doing" }], "Error: status must be one of pending")),
  ];
  assert.deepEqual(latestTaskList(messages), second);
  assert.equal(latestTaskList([message({ type: "text", text: "no list" })]), null);
});

test("a streaming call shows only its finished steps, and its message is re-read as it grows", () => {
  const live = message(call([{ step: "Read", status: "in_progress" }, { step: "Wri" }]));
  assert.deepEqual(latestTaskList([live], live), [{ step: "Read", status: "in_progress" }]);
  assert.equal(parseTaskList({ todos: [{ step: "  ", status: "pending" }] }), null);
  assert.equal(parseTaskList(undefined), null);
});

test("progress counts done steps and names the one in progress", () => {
  const items = parseTaskList({
    todos: [
      { step: "a", status: "completed" },
      { step: "b", status: "in_progress" },
      { step: "c", status: "pending" },
    ],
  });
  assert.ok(items);
  assert.deepEqual(taskProgress(items), { done: 1, total: 3, current: items[1], finished: false });
});

test("the checklist tool rides along only with multi-step tools, in every request path", () => {
  assert.deepEqual(taskListTools(false), []);
  assert.deepEqual(taskListTools(true), ["update_todos"]);
  const adapter = readFileSync(new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url), "utf8");
  assert.equal(adapter.match(/\.\.\.taskListTools\(/g)?.length, 3);
});

test("the composer strip reads the checklist of its own thread, so a side chat or compare pane shows its own", () => {
  const ui = readFileSync(new URL("../src/features/chat/components/task-list.tsx", import.meta.url), "utf8");
  const strip = ui.slice(ui.indexOf("export function TaskListStrip"));
  assert.match(strip, /useAuiState\(\(\{ thread \}\) => \{[\s\S]*?latestTaskList\(thread\.messages, live\)/);
  assert.doesNotMatch(strip.slice(0, strip.indexOf("return (")), /useTaskList\(\)/);
});
