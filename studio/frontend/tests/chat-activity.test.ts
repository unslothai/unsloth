// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type ActivityTranslate,
  arrangeActivity,
  chatToolActivity,
  describeActivity,
  describeGroup,
  groupActivity,
  toolDetail,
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
    ["web_search", { url: "https://www.unsloth.ai/blog" }, "page", "Read unsloth.ai"],
    ["update_todos", { todos: [] }, "Task list updated", null],
    ["read_skill", { name: "pdf" }, "...", null],
    ["search_conversation", { query: "x" }, "...", null],
    ["read_memory", {}, "...", null],
    ["edit_file", edit("src/app.py", "a\nb\nc", "a\nB\nc\nd"), "Edited ./src/app.py (1 replacement)", "Edited app.py (+2 −1)"],
    ["edit_file", edit("notes.md", "", "hi"), "Created", "Created notes.md"],
    ["python", { code: "x" }, { text: "", sessionId: "s", images: [], files: [{ name: "chart.png", size: 1 }] }, "Ran Python · made chart.png"],
    ["terminal", { command: "npm test" }, "ok", "Ran npm test"],
    ["generate_image", { prompt: "a red fox" }, "ok", "Made an image of a red fox"],
    ["browser_click", { ref: "e4" }, "ok", "Clicked on the page"],
    ["update_memory", { key: "editor", value: "You prefer Neovim" }, "ok", "Remembered: You prefer Neovim"],
    ["update_memory", { key: "reply_language", value: null }, "ok", "Forgot reply language"],
    ["mcp__files__read", {}, "ok", "Used files · read"],
    ["web_search", { url: "https://api-docs.deepseek.com/pricing" }, "Failed to fetch URL: timed out.", "Couldn't open api-docs.deepseek.com"],
    ["python", { code: "1/0" }, { text: "Error: ZeroDivisionError", sessionId: "s", images: [] }, "Python stopped with an error"],
    ["terminal", { command: "make" }, "Exit code 2", "make stopped with an error"],
    ["edit_file", edit("a.py", "x", "y"), "Error: 'a.py' does not exist.", "Couldn't edit a.py"],
    ["browser_navigate", { url: "localhost:3000" }, "r", "Couldn't open localhost", true],
  ];
  for (const [name, args, result, line, isError] of cases)
    assert.deepEqual(say([turn("m", tool(name, args, result, isError))]), line ? [line] : [], line ?? name);
});

test("a call runs only while its turn streams; one left without a result was stopped", () => {
  for (const [name, args, running, stopped] of [
    ["python", { code: "import matplotlib.pyplot as plt" }, "Making a chart in Python…", "Ran Python · stopped"],
    ["web_search", { query: "llama sizes" }, "Searching the web for llama sizes…", "Searched the web for llama sizes · stopped"],
    // Arguments still streaming: no subject yet.
    ["web_search", {}, "Using web search…", "Used web search · stopped"],
  ] as const) {
    const live = turn("m", tool(name, args));
    assert.deepEqual([say([live], live), say([live])], [[running], [stopped]]);
  }
});

const done = (id: string, kind: "search" | "read" | "python" | "tool", subject: string, extra = {}) => ({
  id,
  kind,
  subject,
  state: "done" as const,
  ...extra,
});

test("consecutive calls of one kind collapse into one line that names what they covered", () => {
  const lines = (items: Parameters<typeof groupActivity>[0]) => groupActivity(items).map((group) => describeGroup(group.items, tr));
  assert.deepEqual(
    lines([
      done("1", "search", "Qwen4 pricing"),
      done("2", "search", "DeepSeek pricing"),
      done("3", "search", "Qwen4 pricing"),
      done("4", "read", "unsloth.ai"),
      { ...done("5", "search", "Kimi pricing"), state: "failed" },
      ...["a", "b", "c", "d", "e"].map((q) => done(q, "search", q)),
      done("6", "python", "", { files: ["chart.png"] }),
      done("7", "python", "", { files: ["data.csv"] }),
      done("8", "tool", "files · read"),
      done("9", "tool", "github · search"),
      done("10", "tool", "github · search"),
    ]),
    [
      "Searched the web 3 times · Qwen4 pricing and DeepSeek pricing",
      "Read unsloth.ai",
      "Couldn't search for Kimi pricing",
      "Searched the web 5 times · a, b, c, and 2 more",
      "Ran Python 2 times · chart.png and data.csv",
      "Used files · read",
      "Used github · search 2 times",
    ],
  );
});

test("edits group by path, not name, and add up their lines", () => {
  const group = (...edits: [string, [number, number]][]) =>
    describeGroup(
      edits.map(([path, delta], id) => ({ id: `${id}`, kind: "edit", subject: path.split("/").at(-1) ?? "", path, delta, state: "done" })),
      tr,
    );
  assert.equal(group(["src/app.py", [2, 1]], ["src/app.py", [3, 0]]), "Edited app.py (+5 −1)");
  assert.equal(group(["a/index.ts", [1, 0]], ["b/index.ts", [0, 2]]), "Edited 2 files (+1 −2) · index.ts");
  const [call] = chatToolActivity([turn("m", tool("edit_file", { path: ".\\src\\app.py", edits: [] }, "Edited"))]);
  assert.deepEqual([call?.subject, call?.path], ["app.py", "src/app.py"]);
});

test("running work leads, finished follows newest first, and cleared entries stay hidden", () => {
  const states = { a: "done", b: "running", c: "failed", d: "done" } as const;
  const { running, finished, failed } = arrangeActivity(
    Object.entries(states).map(([id, state]) => ({ id, state })),
    new Set(["a"]),
  );
  assert.deepEqual([running.map((item) => item.id), finished.map((item) => item.id), failed], [["b"], ["d", "c"], 1]);
  // A tool id reused by the next turn is a new entry.
  const items = chatToolActivity(["m1", "m2"].map((id) => turn(id, tool("python", { code: id }, "ok", false, "call_0"))));
  assert.deepEqual(arrangeActivity(items, new Set(["m1:call_0"])).finished.map((item) => item.id), ["m2:call_0"]);
});

test("an opened step shows its input and plain, capped output", () => {
  assert.deepEqual(toolDetail(tool("terminal", { command: "npm test" }, { text: "\u001b[32mok\u001b[0m\r\ndone\r\n", sessionId: "s", images: [] })), {
    input: { text: "npm test", language: "bash" },
    output: "ok\ndone",
  });
  assert.equal(toolDetail(tool("x", {}, "y".repeat(50_000)))?.output.length, 20_002);
  assert.equal(toolDetail({ type: "text", text: "hi" }), null);
});
