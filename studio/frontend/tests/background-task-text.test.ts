// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  backgroundHandoffOutput,
  backgroundTaskLabel,
  formatTaskDuration,
  formatTaskDurationLong,
} = await import("../src/features/chat/background-task-text.ts");

// Verbatim shape of backend tool_tasks.handoff_text.
function handoff(label: string, opening: string, body = "Output so far:\nline 1\nline 2"): string {
  return (
    `${body}\n[${opening} Do not start it again.\n` +
    `- See its progress: background_task with {"task_id": "${label}"}\n` +
    `- Wait for it to finish: background_task with {"task_id": "${label}", "action": "wait"}\n` +
    `- Stop it: background_task with {"task_id": "${label}", "action": "stop"}\n` +
    "If the request needs its result, wait for it. If not, tell the user it is running in the background and end your reply.]"
  );
}

const AUTO = handoff(
  "bg-k3f9q2mx",
  "Still running after 10 minutes, so it moved to the background as task bg-k3f9q2mx and keeps running.",
);
const EXPLICIT = handoff(
  "bg-a2b3c4d5",
  "Started in the background as task bg-a2b3c4d5, and it keeps running.",
  "Output so far:\nServing HTTP on 127.0.0.1 port 8000 ...",
);

test("a moved call's card finds its task", () => {
  assert.equal(backgroundTaskLabel(AUTO), "bg-k3f9q2mx");
  assert.equal(backgroundTaskLabel(EXPLICIT), "bg-a2b3c4d5");
});

test("the compact block sent to a nearly full chat is recognized too", () => {
  const compact =
    "Output so far: left out to fit this chat's room.\n" +
    "[Still running after 10 minutes, so it moved to the background as task bg-k3f9q2mx and keeps running. Do not start it again.\n" +
    '- See its progress: background_task with {"task_id": "bg-k3f9q2mx"}]';
  assert.equal(backgroundTaskLabel(compact), "bg-k3f9q2mx");
});

test("the smallest notice, with no output before it, is recognized too", () => {
  const minimal =
    "[In the background as task bg-a2b3c4d5. Do not start it again.\n" +
    '- See its progress: background_task with {"task_id": "bg-a2b3c4d5"}]';
  assert.equal(backgroundTaskLabel(minimal), "bg-a2b3c4d5");
  assert.equal(backgroundHandoffOutput(minimal), "");
});

test("a completion note after the block does not hide the task", () => {
  const withNote = `${AUTO}\n\n[Background task bg-zz99zz99 (make) has ended: finished after 3 minutes, exit code 0. See its output with background_task {"task_id": "bg-zz99zz99"}.]`;
  assert.equal(backgroundTaskLabel(withNote), "bg-k3f9q2mx");
});

test("an ordinary result is not a background task", () => {
  assert.equal(backgroundTaskLabel("hello\n"), null);
  assert.equal(backgroundTaskLabel("progress\n\nExecution timed out after 300 seconds."), null);
  // Program output that only mentions the phrase mid-text is not the status block.
  assert.equal(
    backgroundTaskLabel("[Started in the background as task bg-a2b3c4d5, and it keeps running.]\nmore output"),
    null,
  );
});

test("the card shows the program output without the model instructions", () => {
  assert.equal(backgroundHandoffOutput(AUTO), "line 1\nline 2");
  assert.equal(
    backgroundHandoffOutput(handoff("bg-k3f9q2mx", "Started in the background as task bg-k3f9q2mx, and it keeps running.", "No output yet.")),
    "",
  );
  assert.equal(
    backgroundHandoffOutput(
      handoff(
        "bg-k3f9q2mx",
        "Started in the background as task bg-k3f9q2mx, and it keeps running.",
        "Output so far (last 30 of 120 lines):\nline 91",
      ),
    ),
    "line 91",
  );
});

test("durations read naturally", () => {
  assert.equal(formatTaskDuration(5), "5s");
  assert.equal(formatTaskDuration(600), "10 min");
  assert.equal(formatTaskDuration(3900), "1 h 5 min");
  assert.equal(formatTaskDurationLong(1), "1 second");
  assert.equal(formatTaskDurationLong(19), "19 seconds");
  assert.equal(formatTaskDurationLong(120), "2 minutes");
  assert.equal(formatTaskDurationLong(7200), "2 hours");
});

test("the token count asks for the background tool schemas the completion gets", () => {
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  const start = adapter.indexOf("export async function buildLocalTokenCountExtras");
  const countExtras = adapter.slice(start, adapter.indexOf("\n}\n", start));
  const withTools = countExtras.slice(countExtras.indexOf("enable_tools: true,"));
  assert.match(withTools, /^\s*background_tool_calls: offersBackgroundTasks\(threadId\),$/m);
});

test("temporary chats never opt in to background tasks", () => {
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  const flags = adapter.match(/background_tool_calls: [^,\n]+,/g) ?? [];
  assert.equal(flags.length, 3);
  for (const flag of flags) {
    assert.match(flag, /offersBackgroundTasks\(/);
  }
  assert.match(adapter, /offersBackgroundTasks\([^)]*\): boolean \{\n\s*return !!threadId && !isThreadIncognito\(/);
});

test("a notice printed by the command does not name the card's task", () => {
  const printed = handoff(
    "bg-zzzzzzzz",
    "Started in the background as task bg-zzzzzzzz, and it keeps running.",
    "Output so far:\nolder log:",
  );
  const text = handoff(
    "bg-k3f9q2mx",
    "Started in the background as task bg-k3f9q2mx, and it keeps running.",
    printed,
  );
  assert.equal(backgroundTaskLabel(text), "bg-k3f9q2mx");
  assert.ok(backgroundHandoffOutput(text).includes("bg-zzzzzzzz"));
});
