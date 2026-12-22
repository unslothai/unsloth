// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type ActivityTranslate,
  chatToolActivity,
  describeActivity,
  describeGroup,
  groupActivity,
  researchState,
  withoutResearchCall,
} from "../src/features/chat/lib/activity.ts";
import { en } from "../src/i18n/locales/en.ts";

const tr: ActivityTranslate = (key, values = {}) => {
  let node: unknown = en.chatExtras.activity;
  for (const part of key.split(".")) node = (node as Record<string, unknown>)[part];
  assert.equal(typeof node, "string", `missing chatExtras.activity.${key}`);
  return (node as string).replace(/\{(\w+)\}/g, (_, name: string) => String(values[name] ?? ""));
};
const tool = (toolName: string, args: unknown, result?: unknown, isError?: boolean, toolCallId = toolName) => ({
  type: "tool-call",
  toolCallId,
  toolName,
  args,
  result,
  isError,
});
const turn = (id: string, ...content: unknown[]) => ({ id, content }) as Parameters<typeof chatToolActivity>[0][number];
const say = (...args: Parameters<typeof chatToolActivity>) => chatToolActivity(...args).map((item) => describeActivity(item, tr));
const edit = (path: string, old_string: string, new_string: string) => ({ path, edits: [{ old_string, new_string }] });

test("each call reads as a verb and an object, and a failure in plain words; bookkeeping tools stay out", () => {
  const cases: [string, unknown, unknown, string | null, boolean?][] = [
    ["web_search", { query: "Qwen4 pricing\nmore" }, "ok", "Searched the web for Qwen4 pricing"],
    ["update_todos", { todos: [] }, "Task list updated", null],
    ["read_skill", { name: "pdf" }, "...", null],
    ["edit_file", edit("src/app.py", "a\nb\nc", "a\nB\nc\nd"), "Edited ./src/app.py (1 replacement)", "Edited app.py (+2 −1)"],
    ["python", { code: "x" }, { text: "", sessionId: "s", images: [], files: [{ name: "chart.png", size: 1 }] }, "Ran Python · made chart.png"],
    ["browser_click", { ref: "e4" }, "ok", "Clicked on the page"],
    ["update_memory", { key: "editor", value: "You prefer Neovim" }, "ok", "Remembered: You prefer Neovim"],
    ["mcp__files__read", {}, "ok", "Used files · read"],
    ["web_search", { url: "https://api-docs.deepseek.com/pricing" }, "Failed to fetch URL: timed out.", "Couldn't open api-docs.deepseek.com"],
    ["python", { code: "1/0" }, { text: "Error: ZeroDivisionError", sessionId: "s", images: [] }, "Python stopped with an error"],
    ["python", { code: "1/0" }, "Exit code 1:\nTraceback", "Python stopped with an error"],
    ["terminal", { command: "sleep 99" }, "tick\nExecution timed out after 60 seconds.", "sleep 99 stopped with an error"],
    ["python", { code: "x" }, "Error rate by month\nJan 0.02", "Ran Python"],
    ["terminal", { command: "cat codes.txt" }, "Exit code legend", "Ran cat codes.txt"],
    ["web_search", { url: "https://go.dev/blog" }, "Error handling in Go", "Read go.dev"],
    ["browser_navigate", { url: "localhost:3000" }, "r", "Couldn't open localhost", true],
  ];
  for (const [name, args, result, line, isError] of cases)
    assert.deepEqual(say([turn("m", tool(name, args, result, isError))]), line ? [line] : [], line ?? name);
});

test("a call runs only while its turn streams; one left without a result was stopped", () => {
  for (const [name, args, running, stopped] of [
    ["python", { code: "import matplotlib.pyplot as plt" }, "Making a chart in Python…", "Ran Python · stopped"],
    ["web_search", { query: "llama sizes" }, "Searching the web for llama sizes…", "Searched the web for llama sizes · stopped"],
  ] as const) {
    const live = turn("m", tool(name, args));
    assert.deepEqual([say([live], live), say([live])], [[running], [stopped]]);
  }
});

test("edits group by path, not name, and add up their lines", () => {
  const group = (...edits: [string, [number, number]][]) =>
    describeGroup(
      edits.map(([path, delta], id) => ({ id: `${id}`, kind: "edit", subject: path.split("/").at(-1) ?? "", path, delta, state: "done" })),
      tr,
    );
  assert.equal(group(["src/app.py", [2, 1]], ["src/app.py", [3, 0]]), "Edited app.py (+5 −1)");
  assert.equal(group(["a/index.ts", [1, 0]], ["b/index.ts", [0, 2]]), "Edited 2 files (+1 −2) · index.ts");
});

test("a group keeps its id as newer steps join it", () => {
  const steps = ["c1", "c2", "c3"].map((id) => ({ id, kind: "terminal", subject: "ls", state: "done" }) as const);
  const ids = [1, 2, 3].map((count) => groupActivity(steps.slice(0, count).reverse()).map((group) => group.id));
  assert.deepEqual(ids, [["c1"], ["c1"], ["c1"]]);
});

test("a cancelled research run reads as stopped, and the approved call that started a run is not listed twice", () => {
  assert.deepEqual(["running", "completed", "failed", "cancelled"].map(researchState), ["running", "done", "failed", "stopped"]);
  const calls = chatToolActivity([
    turn("m1", tool("deep_research", { question: "llamas" }, "ok")),
    turn("m2", tool("deep_research", { question: "alpacas" }, "ok"), tool("python", {}, "ok")),
  ]);
  assert.deepEqual(withoutResearchCall(calls, "m2").map((item) => item.messageId + item.kind), ["m1research", "m2python"]);
  assert.equal(withoutResearchCall(calls, null).length, 3);
});
