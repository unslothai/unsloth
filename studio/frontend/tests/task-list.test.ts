// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { latestTaskList, parseTaskList, taskListMarkdown, taskProgress, updatesTaskList } from "../src/features/chat/lib/task-list.ts";

const message = (...calls: [unknown, string?][]) => ({
  content: calls.map(([todos, result]) => ({ type: "tool-call", toolName: "update_todos", args: { todos }, result })),
});
const step = (name: string, status = "completed") => ({ step: name, status });

test("the chat shows the latest accepted list, and only the finished steps of a streaming one", () => {
  const latest = [step("Plan"), step("Build")];
  const rejected: [unknown, string] = [[step("x", "doing")], "Error: status must be one of pending"];
  assert.deepEqual(latestTaskList([message([[step("Plan")], "ok"]), message([latest, "ok"], rejected)]), latest);
  const live = message([[step("Read", "in_progress"), { step: "Wri" }]]);
  assert.deepEqual(latestTaskList([live], live), [step("Read", "in_progress")]);
});

test("a list a tool rule or the user refused never replaces the accepted one", () => {
  const accepted = message([[step("Plan", "in_progress")], "ok"]);
  for (const outcome of ["blocked", "denied"]) {
    const refused = message([[step("Plan")], "nothing ran"]);
    Object.assign(refused.content[0], { provenance: { approval_outcome: outcome } });
    assert.deepEqual(latestTaskList([accepted, refused]), [step("Plan", "in_progress")]);
    assert.equal(updatesTaskList(refused), false);
  }
});

test("only the reply that sent the list is working on it", () => {
  assert.deepEqual([message([[step("a")]]), message(), undefined].map(updatesTaskList), [true, false, false]);
});

test("progress names the step in progress, and the list saves as Markdown", () => {
  const items = parseTaskList({ todos: [step("a"), step("b\nc", "in_progress"), step("d", "pending")] }) ?? [];
  assert.deepEqual(taskProgress(items), { done: 1, total: 3, current: items[1], finished: false });
  assert.equal(taskListMarkdown(items, "Plan"), "# Plan\n\n- [x] a\n- [ ] b c\n- [ ] d\n");
});
