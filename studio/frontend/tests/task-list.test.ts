// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { latestTaskList, parseTaskList, taskListMarkdown, taskProgress } from "../src/features/chat/lib/task-list.ts";

const message = (...calls: [unknown, string?][]) => ({
  content: calls.map(([todos, result]) => ({ type: "tool-call", toolName: "update_todos", args: { todos }, result })),
});
const step = (name: string, status = "completed") => ({ step: name, status });

test("the chat shows the latest accepted list, and only the finished steps of a streaming one", () => {
  const second = [step("Plan"), step("Build")];
  assert.deepEqual(
    latestTaskList([
      message([[step("Plan"), step("Build", "in_progress")], "Task list updated"]),
      message([second, "Task list updated"], [[step("x", "doing")], "Error: status must be one of pending"]),
    ]),
    second,
  );
  assert.equal(latestTaskList([message()]), null);
  const live = message([[step("Read", "in_progress"), { step: "Wri" }]]);
  assert.deepEqual(latestTaskList([live], live), [step("Read", "in_progress")]);
  for (const bad of [undefined, { todos: [step("  ", "pending")] }]) assert.equal(parseTaskList(bad), null);
});

test("progress names the step in progress, and the list saves as Markdown", () => {
  const items = parseTaskList({ todos: [step("a"), step("b\nc", "in_progress"), step("d", "pending")] });
  assert.ok(items);
  assert.deepEqual(taskProgress(items), { done: 1, total: 3, current: items[1], finished: false });
  assert.equal(taskListMarkdown(items, "Plan"), "# Plan\n\n- [x] a\n- [ ] b c\n- [ ] d\n");
});
