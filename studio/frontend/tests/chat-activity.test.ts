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
  assert.deepEqual(
    say([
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
    ]),
    [
      "Couldn't open api-docs.deepseek.com",
      "Python stopped with an error",
      "make stopped with an error",
      "Couldn't edit a.py",
      "Couldn't open localhost",
    ],
  );
});

test("a call runs only while its turn streams, in the present tense; one left without a result was stopped", () => {
  const turn = (id: string, call: ReturnType<typeof tool>) => ({
    id,
    content: [call],
  });
  for (const [call, line, stopped] of [
    [
      tool("c1", "python", { code: "import matplotlib.pyplot as plt" }),
      "Making a chart in Python…",
      "Ran Python · stopped",
    ],
    [
      tool("c2", "web_search", { query: "llama sizes" }),
      "Searching the web for llama sizes…",
      "Searched the web for llama sizes · stopped",
    ],
    // The arguments are still streaming, so there is no subject to name yet.
    [tool("c3", "web_search", {}), "Using web search…", "Used web search · stopped"],
  ] as const) {
    const live = turn("m1", call);
    assert.deepEqual(say([live], live), [line]);
    assert.equal(chatToolActivity([live], live)[0]?.state, "running");
    assert.deepEqual(say([live]), [stopped]);
    assert.equal(chatToolActivity([live])[0]?.state, "stopped");
  }
  assert.equal(
    chatToolActivity([turn("m5", tool("c6", "x", {}, "r", true))])[0]?.state,
    "failed",
  );
});

const done = (
  id: string,
  kind: "search" | "read" | "python" | "tool",
  subject: string,
  extra = {},
) => ({ id, kind, subject, state: "done" as const, ...extra });

test("consecutive calls of one kind collapse into one line that names what they covered", () => {
  const items = [
    done("1", "search", "Qwen4 pricing"),
    done("2", "search", "DeepSeek pricing"),
    done("3", "search", "Qwen4 pricing"),
    done("4", "read", "unsloth.ai"),
    { ...done("5", "search", "Kimi pricing"), state: "failed" as const },
    ...["a", "b", "c", "d", "e"].map((q, i) => done(`${6 + i}`, "search", q)),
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
  assert.equal(
    describeGroup(
      [
        done("1", "python", "", { files: ["chart.png"] }),
        done("2", "python", "", { files: ["data.csv"] }),
      ],
      tr,
    ),
    "Ran Python 2 times · chart.png and data.csv",
  );
  const groups = groupActivity([
    done("3", "tool", "files · read"),
    done("4", "tool", "github · search"),
    done("5", "tool", "github · search"),
  ]);
  assert.deepEqual(
    groups.map((group) => describeGroup(group.items, tr)),
    ["Used files · read", "Used github · search 2 times"],
  );
});

test("running work leads, finished work follows newest first, and cleared entries stay hidden", () => {
  const { running, finished, failed } = arrangeActivity(
    [
      { id: "a", state: "done" as const },
      { id: "b", state: "running" as const },
      { id: "c", state: "failed" as const },
      { id: "d", state: "done" as const },
    ],
    new Set(["a"]),
  );
  assert.deepEqual(
    [running, finished].map((list) => list.map((item) => item.id)),
    [["b"], ["d", "c"]],
  );
  assert.equal(failed, 1);
  // A tool id the next turn reuses is a new entry, so clearing the old one does not hide it.
  const items = chatToolActivity(
    ["m1", "m2"].map((id) => ({
      id,
      content: [tool("call_0", "python", { code: id }, "ok")],
    })),
  );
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

test("edits of one file count once, with the lines they changed in all", () => {
  const edit = (id: string, path: string, delta: [number, number]) => ({
    id,
    kind: "edit" as const,
    subject: path.split("/").at(-1) ?? path,
    path,
    delta,
    state: "done" as const,
  });
  assert.equal(
    describeGroup([edit("1", "src/app.py", [2, 1]), edit("2", "src/app.py", [3, 0])], tr),
    "Edited app.py (+5 −1)",
  );
  // Two folders can hold files of one name.
  assert.equal(
    describeGroup([edit("1", "a/index.ts", [1, 0]), edit("2", "b/index.ts", [0, 2])], tr),
    "Edited 2 files (+1 −2) · index.ts",
  );
  const [call] = chatToolActivity([
    { id: "m1", content: [tool("c1", "edit_file", { path: ".\\src\\app.py", edits: [] }, "Edited")] },
  ]);
  assert.deepEqual([call?.subject, call?.path], ["app.py", "src/app.py"]);
});

test("an opened step shows its command and plain output, whatever the terminal added", () => {
  assert.deepEqual(
    toolDetail(tool("c1", "terminal", { command: "npm test" }, { text: "\u001b[32mok\u001b[0m\r\ndone\r\n", sessionId: "s", images: [] })),
    { input: { text: "npm test", language: "bash" }, output: "ok\ndone" },
  );
  assert.deepEqual(toolDetail(tool("c2", "python", { code: "print(1)" })), {
    input: { text: "print(1)", language: "python" },
    output: "",
  });
  assert.equal(toolDetail(tool("c3", "x", {}, "y".repeat(50_000)))?.output.length, 20_002);
  assert.equal(toolDetail({ type: "text", text: "hi" }), null);
});
