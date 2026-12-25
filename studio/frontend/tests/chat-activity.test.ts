// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as activity from "../src/features/chat/lib/activity.ts";
import { stableList } from "../src/features/chat/lib/stable-list.ts";
import { en } from "../src/i18n/locales/en.ts";

const tr: activity.ActivityTranslate = (key, values = {}) => {
  const text = key.split(".").reduce<unknown>((node, part) => (node as Record<string, unknown>)[part], en.chatExtras.activity);
  assert.equal(typeof text, "string", `missing chatExtras.activity.${key}`);
  return (text as string).replace(/\{(\w+)\}/g, (_, name: string) => String(values[name] ?? ""));
};
const tool = (toolName: string, args: unknown, result?: unknown, isError?: boolean) => ({ type: "tool-call", toolCallId: toolName, toolName, args, result, isError });
const turn = (id: string, ...content: unknown[]) => ({ id, content });
const say = (...args: Parameters<typeof activity.chatToolActivity>) => activity.chatToolActivity(...args).map((item) => activity.describeActivity(item, tr));

test("each call reads as a verb and an object, and a failure in plain words; bookkeeping tools stay out", () => {
  const edits = [{ old_string: "a\nb\nc", new_string: "a\nB\nc\nd" }];
  const cases: [string, unknown, unknown, string | null, boolean?][] = [
    ["web_search", { query: "Qwen4 pricing\nmore" }, "ok", "Searched the web for Qwen4 pricing"],
    ["web_search", { url: "https://go.dev/blog" }, "Error handling in Go", "Read go.dev"],
    ["update_todos", { todos: [] }, "Task list updated", null],
    ["edit_file", { path: "src/app.py", edits }, "Edited ./src/app.py (1 replacement)", "Edited app.py (+2 −1)"],
    ["edit_file", { path: "new.py", edits: [{ old_string: "", new_string: "a" }, ...edits] }, "Created new.py (1 lines)", "Created new.py"],
    ["python", {}, { text: "", files: [{ name: "chart.png" }] }, "Ran Python · made chart.png"],
    ["python", {}, "Exit code 1:\nTraceback", "Python stopped with an error"],
    ["python", {}, "Error: 0.02\nBlocked: 0", "Ran Python"],
    ["python", {}, "Error: unsafe code detected (os.system). Rewrite it.", "Python stopped with an error"],
    ["terminal", { command: "sudo ls" }, "Blocked command(s) for safety: sudo", "sudo ls stopped with an error"],
    ["terminal", { command: "sleep 99" }, "tick\nExecution timed out after 60 seconds.", "sleep 99 stopped with an error"],
    ["mcp__files__read", {}, "ok", "Used files · read"],
    ["browser_navigate", { url: "localhost:3000" }, "r", "Couldn't open localhost", true],
  ];
  for (const [name, args, result, line, isError] of cases) assert.deepEqual(say([turn("m", tool(name, args, result, isError))]), line ? [line] : []);
});

test("a call runs only while its turn streams; one left without a result was stopped", () => {
  const live = turn("m", tool("python", { code: "import matplotlib.pyplot as plt" }));
  assert.deepEqual([say([live], live), say([live])], [["Making a chart in Python…"], ["Ran Python · stopped"]]);
});

test("edits group by path, not name, and a group keeps its id as newer steps join it", () => {
  const step = (id: string, path: string, delta: [number, number]) => ({ id, kind: "edit", subject: path.slice(2), path, delta, state: "done" }) as const;
  const [first, again, other] = [step("1", "a/x.ts", [2, 1]), step("2", "a/x.ts", [3, 0]), step("3", "b/x.ts", [0, 2])];
  assert.equal(activity.describeGroup([first, again], tr), "Edited x.ts (+5 −1)");
  assert.equal(activity.describeGroup([first, other], tr), "Edited 2 files (+2 −3) · x.ts");
  for (const steps of [[first], [again, first], [other, again, first]]) assert.deepEqual(activity.groupActivity(steps).map(({ id }) => id), ["1"]);
});

test("a step that finishes changes only the newest chunk of the list, so the other rows are not drawn again", () => {
  const steps = Array.from({ length: 45 }, (_, at) => ({ id: `${at}`, kind: at % 2 ? "python" : "search", subject: "x", state: "done" }) as const);
  const chunks = (count: number) => activity.chunkFromOldest(activity.groupActivity(steps.slice(0, count).reverse()), 20);
  const [before, after] = [chunks(44), chunks(45)];
  assert.deepEqual([before, after].map((list) => list.map((chunk) => chunk.length)), [[4, 20, 20], [5, 20, 20]]);
  assert.deepEqual(after.map((chunk, at) => activity.sameGroups(chunk, before[at])), [false, true, true]);
  assert.deepEqual(after.flat().map(({ id }) => id), activity.groupActivity([...steps].reverse()).map(({ id }) => id));
  assert.deepEqual([chunks(40).length, chunks(41).length, chunks(0).length], [2, 3, 0]);
});

test("a cancelled research run reads as stopped, and the approved call that started a run is not listed twice", () => {
  assert.deepEqual(["running", "completed", "failed", "cancelled"].map(activity.researchState), ["running", "done", "failed", "stopped"]);
  const research = tool("deep_research", { question: "llamas" }, "ok");
  const calls = activity.chatToolActivity([turn("m1", research), turn("m2", research, tool("python", {}, "ok"))]);
  const left = (run: string | null) => activity.withoutResearchCall(calls, run).map((item) => item.messageId + item.kind);
  assert.deepEqual([left("m2"), left(null).length], [["m1research", "m2python"], 3]);
});

test("a streamed token hands back the same list, and a call that moves, ends or stops does not", () => {
  const stable = stableList<activity.ToolActivity>();
  let reads = 0;
  const done = { ...tool("edit_file", {}, "ok"), get args() { reads += 1; return { path: "a.ts", edits: [] }; } };
  const open = { ...tool("terminal", { command: "ls" }), toolCallId: "t" };
  const read = (content: unknown[], running = true) => {
    const live = { id: "a", content };
    return stable(activity.chatToolActivity([turn("u"), live], running ? live : undefined));
  };
  const first = read([done, open, { type: "text", text: "H" }]);
  assert.deepEqual(first.map((item) => item.state), ["done", "running"]);
  assert.equal(read([done, open, { type: "text", text: "Hi" }]), first);
  assert.equal(reads, 1, "a finished call is read once");
  assert.deepEqual(read([{ type: "text", text: "H" }, done, open]).map((item) => item.part), [1, 2]);
  assert.deepEqual(read([done, { ...open, result: "ok" }]).map((item) => item.state), ["done", "done"]);
  assert.deepEqual(read([done, open], false).map((item) => item.state), ["done", "stopped"]);
});

test("a call that moved to the background follows its task, and one whose call was edited away is still listed", () => {
  const notice = "Output so far:\ntick\n[Started in the background as task bg-k3f9q2mx, and it keeps running. Do not start it again.\n- See its progress: background_task with {}]";
  const [call, plain] = activity.chatToolActivity([turn("m", tool("terminal", { command: "npm test" }, notice), tool("terminal", { command: "ls" }, "ok"))]);
  assert.deepEqual([call.task, plain.task], ["bg-k3f9q2mx", undefined]);
  const task = { label: "bg-k3f9q2mx", kind: "terminal", command: "npm test", state: "running", exitCode: null, note: "" } as const;
  const orphan = { ...task, label: "bg-aaaaaaaa" };
  assert.deepEqual(activity.tasksWithoutCall([task, orphan, { ...orphan, state: "finished" }], [call, plain]), [orphan]);
  const ends = [{}, { state: "stopped" }, { state: "finished", exitCode: 0 }, { state: "finished", exitCode: 3 }, { state: "finished", note: "Execution error: x" }, { state: "finished" }] as const;
  assert.deepEqual(ends.map((end) => activity.taskActivityState({ ...task, ...end })), ["running", "stopped", "done", "failed", "failed", "done"]);
});

test("elapsed time keeps its width as it ticks", () => {
  assert.deepEqual([0, 41.9, 65, 724, 7440].map(activity.formatElapsed), ["0s", "41s", "1m 05s", "12m 04s", "2h 04m"]);
});
