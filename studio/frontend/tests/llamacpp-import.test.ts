// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { after, before, test } from "node:test";

import type { ViteDevServer } from "vite";
import type { ParsedConversation } from "../src/features/chat/types.ts";
import { createSsrServer } from "./helpers/vite-ssr.ts";

let vite: ViteDevServer;
let parseImportText: (text: string, filename: string) => ParsedConversation[];

before(async () => {
  vite = await createSsrServer();
  const loaded = await vite.ssrLoadModule("/src/features/chat/utils/chat-import.ts");
  parseImportText = loaded.parseImportText as typeof parseImportText;
});

after(() => vite.close());

const PNG = "data:image/png;base64,iVBORw0KGgo=";
const ROOT = ["root", null, "system", "", { type: "root" }] as const;
type Row = readonly [string, string | null, string, string, object?];

const read = (rows: Row[], currNode: string) => {
  const lines = [
    { harness: "llama.app", type: "session", id: "c", name: "Dot", currNode },
    ...rows.map(([id, parent, role, content, rest], at) => ({
      type: "message",
      message: { id, parent, role, content, convId: "c", type: "text", timestamp: 1_790_000_000_000 + at, ...rest },
    })),
  ];
  return parseImportText(lines.map((line) => JSON.stringify(line)).join("\n"), "x.jsonl")[0].messages;
};

test("an agentic turn keeps its thinking, tool call and result, pictures and files", () => {
  const messages = read(
    [
      ROOT,
      ["u", "root", "user", "What is this?", {
        extra: [
          { type: "IMAGE", name: "dot.png", base64Url: PNG },
          { type: "TEXT", name: "notes.txt", content: "Look closely." },
        ],
      }],
      ["a", "u", "assistant", "Looking.", {
        reasoningContent: "Need a tool",
        toolCalls: [{ id: "t1", type: "function", function: { name: "read", arguments: '{"p":1}' } }],
      }],
      ["t", "a", "tool", "1x1", { toolCallId: "t1" }],
      ["s", "t", "assistant", "Summary for the model", { type: "compaction" }],
      ["b", "s", "assistant", "<<<reasoning_content_start>>>hmm<<<reasoning_content_end>>>A dot."],
    ],
    "b",
  );
  assert.deepEqual(
    messages.map(({ content }) => content),
    [
      [{ type: "image", image: PNG }, { type: "text", text: "What is this?\n\nnotes.txt:\n\nLook closely." }],
      [
        { type: "reasoning", text: "Need a tool" },
        { type: "text", text: "Looking." },
        { type: "tool-call", toolCallId: "t1", toolName: "read", args: { p: 1 }, result: "1x1" },
      ],
      [{ type: "reasoning", text: "hmm" }, { type: "text", text: "A dot." }],
    ],
  );
  assert.deepEqual(messages.map(({ parentId }) => parentId), [null, messages[0].id, messages[1].id]);
});

test("every branch is kept and the one that was open comes last", () => {
  const [u, second, first] = read(
    [ROOT, ["u", "root", "user", "Hi"], ["a1", "u", "assistant", "First"], ["a2", "u", "assistant", "Second"]],
    "a1",
  );
  assert.deepEqual(first.content, [{ type: "text", text: "First" }]);
  assert.deepEqual([second.parentId, first.parentId], [u.id, u.id]);
  assert.ok(first.createdAt > second.createdAt);
});

const reusedCall = {
  toolCalls: [{ id: "call_0", function: { name: "read", arguments: "{}" } }],
};
const toolResults = (messages: ParsedConversation["messages"]) =>
  messages.flatMap(({ content }) =>
    (content as ReadonlyArray<{ type: string; result?: string }>)
      .filter((part) => part.type === "tool-call")
      .map((part) => part.result),
  );

test("reused tool call IDs keep each result in legacy and JSONL exports", () => {
  const rows: Row[] = [
    ["u", null, "user", "query"],
    ["a", "u", "assistant", "", reusedCall],
    ["t", "a", "tool", "first", { toolCallId: "call_0" }],
    ["b", "t", "assistant", "", reusedCall],
    ["s", "b", "tool", "", { toolCallId: "call_0" }],
  ];
  assert.deepEqual(toolResults(read(rows, "s")), ["first", ""]);
  const legacy = {
    conv: { id: "import-check-001", name: "A", currNode: "s" },
    messages: rows.map(([id, parent, role, content, rest], at) => ({
      type: "text", timestamp: 1_800_000_000_000 + at, id, parent, role, content, ...rest,
    })),
  };
  const imported = parseImportText(JSON.stringify(legacy), "A.json");
  assert.equal(imported.length, 1);
  assert.deepEqual(toolResults(imported[0].messages), ["first", ""]);
});

test("reused tool call IDs in sibling branches do not share results", () => {
  const rows: Row[] = [
    ROOT,
    ["u", "root", "user", "query"],
    ["a1", "u", "assistant", "", reusedCall],
    ["t1", "a1", "tool", "left", { toolCallId: "call_0" }],
    ["a2", "u", "assistant", "", reusedCall],
    ["t2", "a2", "tool", "right", { toolCallId: "call_0" }],
    ["a3", "u", "assistant", "", reusedCall],
  ];
  assert.deepEqual(toolResults(read(rows, "t2")), ["left", undefined, "right"]);
  assert.deepEqual(toolResults(read(rows, "t1")), ["right", undefined, "left"]);
});

test("parallel and alternate tool results keep their nearest call", () => {
  const parallel = {
    toolCalls: [
      { id: "x", function: { name: "read", arguments: "{}" } },
      { id: "y", function: { name: "read", arguments: "{}" } },
    ],
  };
  const messages = read(
    [
      ["a", null, "assistant", "", parallel],
      ["t1", "a", "tool", "Y", { toolCallId: "y" }],
      ["t2", "t1", "tool", "X", { toolCallId: "x" }],
      ["alternate", "t1", "tool", "other X", { toolCallId: "x" }],
    ],
    "t2",
  );
  assert.deepEqual(toolResults(messages), ["X", "Y"]);
});

test("tool results without a parent link still match by call ID", () => {
  const messages = read(
    [
      ["a", null, "assistant", "", reusedCall],
      ["t", null, "tool", "unlinked", { toolCallId: "call_0" }],
    ],
    "a",
  );
  assert.deepEqual(toolResults(messages), ["unlinked"]);
});
