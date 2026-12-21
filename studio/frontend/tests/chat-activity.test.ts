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
} from "../src/features/chat/lib/activity.ts";
import { en } from "../src/i18n/locales/en.ts";

// The English catalog, as the panel reads it.
const tr: ActivityTranslate = (key, values = {}) => {
  let node: unknown = en.chatExtras.activity;
  for (const part of key.split("."))
    node = (node as Record<string, unknown>)[part];
  assert.equal(typeof node, "string", `missing chatExtras.activity.${key}`);
  return (node as string).replace(/\{(\w+)\}/g, (_, name: string) =>
    String(values[name] ?? ""),
  );
};
const say = (
  messages: Parameters<typeof chatToolActivity>[0],
  live?: Parameters<typeof chatToolActivity>[1],
) => chatToolActivity(messages, live).map((item) => describeActivity(item, tr));

const tool = (
  toolCallId: string,
  toolName: string,
  args: unknown,
  result?: unknown,
  isError?: boolean,
) => ({
  type: "tool-call",
  toolCallId,
  toolName,
  args,
  result,
  isError,
});

test("each call reads as a verb and an object; bookkeeping tools stay out", () => {
  const messages = [
    {
      id: "m1",
      content: [
        { type: "text", text: "hi" },
        tool("c1", "web_search", { query: "Qwen4 pricing\nmore" }, "ok"),
        tool(
          "c2",
          "web_search",
          { url: "https://www.unsloth.ai/blog" },
          "page",
        ),
        tool("c3", "update_todos", { todos: [] }, "Task list updated"),
        tool("c4", "read_skill", { name: "pdf" }, "..."),
        tool("c5", "search_conversation", { query: "x" }, "..."),
        tool("c6", "read_memory", {}, "..."),
      ],
    },
    {
      id: "m2",
      content: [
        tool(
          "c7",
          "edit_file",
          {
            path: "src/app.py",
            edits: [{ old_string: "a\nb\nc", new_string: "a\nB\nc\nd" }],
          },
          "Edited ./src/app.py (1 replacement)",
        ),
        tool(
          "c8",
          "edit_file",
          { path: "notes.md", edits: [{ old_string: "", new_string: "hi" }] },
          "Created",
        ),
        tool(
          "c9",
          "python",
          { code: "plt.plot(x)" },
          {
            text: "",
            sessionId: "s",
            images: [],
            files: [{ name: "chart.png", size: 1 }],
          },
        ),
        tool("c10", "terminal", { command: "npm test" }, "ok"),
        tool("c11", "generate_image", { prompt: "a red fox" }, "ok"),
        tool("c12", "browser_click", { ref: "e4" }, "ok"),
        tool(
          "c13",
          "update_memory",
          { scope: "personal", key: "editor", value: "You prefer Neovim" },
          "ok",
        ),
        tool(
          "c14",
          "update_memory",
          { scope: "personal", key: "reply_language", value: null },
          "ok",
        ),
        tool("c15", "mcp__files__read", {}, "ok"),
      ],
    },
  ];
  assert.deepEqual(say(messages), [
    "Searched the web for Qwen4 pricing",
    "Read unsloth.ai",
    "Edited app.py (+2 −1)",
    "Created notes.md",
    "Ran Python · made chart.png",
    "Ran npm test",
    "Made an image of a red fox",
    "Clicked on the page",
    "Remembered: You prefer Neovim",
    "Forgot reply language",
    "Used files · read",
  ]);
});

test("failures say what went wrong in plain words, never the raw error", () => {
  const lines = say([
    {
      id: "m1",
      content: [
        tool(
          "c1",
          "web_search",
          { url: "https://api-docs.deepseek.com/pricing" },
          "Failed to fetch URL: timed out.",
        ),
        tool(
          "c2",
          "python",
          { code: "1/0" },
          { text: "Error: ZeroDivisionError", sessionId: "s", images: [] },
        ),
        tool("c3", "terminal", { command: "make" }, "Exit code 2"),
        tool(
          "c4",
          "edit_file",
          { path: "a.py", edits: [{ old_string: "x", new_string: "y" }] },
          "Error: 'a.py' does not exist.",
        ),
        tool("c5", "browser_navigate", { url: "localhost:3000" }, "r", true),
      ],
    },
  ]);
  assert.deepEqual(lines, [
    "Couldn't open api-docs.deepseek.com",
    "Python stopped with an error",
    "make stopped with an error",
    "Couldn't edit a.py",
    "Couldn't open localhost",
  ]);
  for (const line of lines)
    assert.doesNotMatch(line, /Error|Exit code|timed out/);
});

test("only the running step gets a present-tense sentence", () => {
  const live = {
    id: "m1",
    content: [
      tool("c1", "python", { code: "import matplotlib.pyplot as plt" }),
    ],
  };
  assert.deepEqual(say([live], live), ["Making a chart in Python…"]);
  const search = {
    id: "m2",
    content: [tool("c2", "web_search", { query: "llama sizes" })],
  };
  assert.deepEqual(say([search], search), [
    "Searching the web for llama sizes…",
  ]);
});

const done = (
  id: string,
  kind: "search" | "read" | "python" | "tool",
  subject: string,
  extra = {},
) => ({
  id,
  kind,
  subject,
  state: "done" as const,
  ...extra,
});

test("consecutive calls of one kind collapse into one line that names what they covered", () => {
  const items = [
    done("1", "search", "Qwen4 pricing"),
    done("2", "search", "DeepSeek pricing"),
    done("3", "search", "Qwen4 pricing"),
    done("4", "read", "unsloth.ai"),
    { ...done("5", "search", "Kimi pricing"), state: "failed" as const },
    done("6", "search", "a"),
    done("7", "search", "b"),
    done("8", "search", "c"),
    done("9", "search", "d"),
    done("10", "search", "e"),
  ];
  const groups = groupActivity(items);
  assert.deepEqual(
    groups.map((group) => group.items.map((item) => item.id)),
    [["1", "2", "3"], ["4"], ["5"], ["6", "7", "8", "9", "10"]],
  );
  assert.deepEqual(
    groups.map((group) => describeGroup(group.items, tr)),
    [
      "Searched the web 3 times · Qwen4 pricing and DeepSeek pricing",
      "Read unsloth.ai",
      "Couldn't search for Kimi pricing",
      "Searched the web 5 times · a, b, c, and 2 more",
    ],
  );
});

test("grouped runs of code name their files, and different tools never merge", () => {
  const python = [
    done("1", "python", "", { files: ["chart.png"] }),
    done("2", "python", "", { files: ["data.csv"] }),
  ];
  assert.equal(
    describeGroup(python, tr),
    "Ran Python 2 times · chart.png and data.csv",
  );
  const tools = [
    done("3", "tool", "files · read"),
    done("4", "tool", "github · search"),
    done("5", "tool", "github · search"),
  ];
  const groups = groupActivity(tools);
  assert.equal(groups.length, 2);
  assert.equal(
    describeGroup(groups[1]?.items ?? [], tr),
    "Used github · search 2 times",
  );
});

test("a call is running only while its turn streams; one left without a result afterwards is dropped", () => {
  const live = {
    id: "m3",
    content: [tool("c4", "terminal", { command: "ls" })],
  };
  assert.equal(chatToolActivity([live], live)[0]?.state, "running");
  const ended = {
    id: "m4",
    content: [tool("c5", "terminal", { command: "ls" })],
  };
  assert.deepEqual(chatToolActivity([ended]), []);
  assert.equal(
    chatToolActivity([
      { id: "m5", content: [tool("c6", "x", {}, "r", true)] },
    ])[0]?.state,
    "failed",
  );
});

test("running work leads, finished work follows newest first, and cleared entries stay hidden", () => {
  const items = [
    { id: "a", state: "done" as const },
    { id: "b", state: "running" as const },
    { id: "c", state: "failed" as const },
    { id: "d", state: "done" as const },
  ];
  const { running, finished } = arrangeActivity(items, new Set(["a"]));
  assert.deepEqual(
    running.map((item) => item.id),
    ["b"],
  );
  assert.deepEqual(
    finished.map((item) => item.id),
    ["d", "c"],
  );
});

test("a tool id the next turn reuses is a new entry, so clearing the old one does not hide it", () => {
  const first = {
    id: "m1",
    content: [tool("call_0", "python", { code: "a" }, "ok")],
  };
  const second = {
    id: "m2",
    content: [tool("call_0", "python", { code: "b" }, "ok")],
  };
  const items = chatToolActivity([first, second]);
  assert.deepEqual(
    items.map((item) => item.id),
    ["m1:call_0", "m2:call_0"],
  );
  assert.deepEqual(
    arrangeActivity(items, new Set(["m1:call_0"])).finished.map(
      (item) => item.id,
    ),
    ["m2:call_0"],
  );
});
