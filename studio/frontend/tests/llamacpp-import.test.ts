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
  const loaded = await vite.ssrLoadModule(
    "/src/features/chat/utils/chat-import.ts",
  );
  parseImportText = loaded.parseImportText as typeof parseImportText;
});

after(async () => {
  await vite.close();
});

const PNG = "data:image/png;base64,iVBORw0KGgo=";
const START = Date.UTC(2026, 10, 3);

type Row = Record<string, unknown> & { id: string; parent: string | null };

const row = (
  id: string,
  parent: string | null,
  role: string,
  content: string,
  rest = {},
): Row => ({
  id,
  parent,
  role,
  content,
  convId: "c",
  type: "text",
  children: [],
  ...rest,
});

const read = (rows: Row[], conv: Record<string, unknown> = {}) => {
  const lines = [
    {
      harness: "llama.app",
      type: "session",
      id: "c",
      name: "Dot",
      currNode: rows.at(-1)?.id,
      ...conv,
    },
    ...rows.map((message, at) => ({
      message: { timestamp: START + at, ...message },
      type: "message",
    })),
  ];
  const [chat] = parseImportText(
    lines.map((line) => JSON.stringify(line)).join("\n"),
    "x.jsonl",
  );
  return chat;
};

const ROOT = row("root", null, "system", "", { type: "root" });

test("an agentic turn keeps its thinking, tool call and result, pictures and files", () => {
  const chat = read([
    ROOT,
    row("s", "root", "system", "Be brief.", { type: "system" }),
    row("u", "s", "user", "What is this?", {
      extra: [
        { type: "IMAGE", name: "dot.png", base64Url: PNG },
        { type: "TEXT", name: "notes.txt", content: "Look closely." },
        {
          type: "PDF",
          name: "scan.pdf",
          content: "",
          images: [PNG],
          processedAsImages: true,
        },
      ],
    }),
    row("a", "u", "assistant", "Looking.", {
      reasoningContent: "Need a tool",
      // The exporter parses toolCalls; the database keeps them as text.
      toolCalls: [
        {
          id: "t1",
          type: "function",
          function: { name: "read", arguments: '{"p":1}' },
        },
      ],
    }),
    row("t", "a", "tool", "1x1", { toolCallId: "t1" }),
    row("c", "t", "assistant", "Summary for the model", { type: "compaction" }),
    row("n", "c", "user", "cwd changed", { isSynthetic: true }),
    row("b", "n", "assistant", "A dot."),
  ]);
  assert.equal(chat.title, "Dot");
  assert.deepEqual(
    chat.messages.map(({ role, content }) => [role, content]),
    [
      ["system", [{ type: "text", text: "Be brief." }]],
      [
        "user",
        [
          { type: "image", image: PNG },
          { type: "image", image: PNG },
          {
            type: "text",
            text: "What is this?\n\nnotes.txt:\n\nLook closely.\n\nscan.pdf",
          },
        ],
      ],
      [
        "assistant",
        [
          { type: "reasoning", text: "Need a tool" },
          { type: "text", text: "Looking." },
          {
            type: "tool-call",
            toolCallId: "t1",
            toolName: "read",
            args: { p: 1 },
            result: "1x1",
          },
        ],
      ],
      ["assistant", [{ type: "text", text: "A dot." }]],
    ],
  );
  const ids = chat.messages.map(({ id }) => id);
  assert.deepEqual(
    chat.messages.map(({ parentId }) => parentId),
    [null, ...ids.slice(0, 3)],
  );
});

test("every branch is kept and the one that was open comes last", () => {
  const chat = read(
    [
      ROOT,
      row("u", "root", "user", "Hi"),
      row("a1", "u", "assistant", "First"),
      row("a2", "u", "assistant", "Second"),
    ],
    { currNode: "a1" },
  );
  const [u, second, first] = chat.messages;
  assert.deepEqual(
    [second, first].map(({ content }) => content),
    [[{ type: "text", text: "Second" }], [{ type: "text", text: "First" }]],
  );
  assert.deepEqual([second.parentId, first.parentId], [u.id, u.id]);
  assert.ok(first.createdAt > second.createdAt);
});

test("thinking that older builds wrote into the text is split out", () => {
  const chat = read([
    ROOT,
    row("u", "root", "user", "Hi"),
    row(
      "a",
      "u",
      "assistant",
      "<<<reasoning_content_start>>>hmm<<<reasoning_content_end>>>Hello",
      {
        toolCalls: "",
      },
    ),
  ]);
  assert.deepEqual(chat.messages[1].content, [
    { type: "reasoning", text: "hmm" },
    { type: "text", text: "Hello" },
  ]);
});

test("the settings file of a full backup holds no chat", () => {
  assert.deepEqual(
    parseImportText('{"config":{"theme":"dark"}}', "settings.json"),
    [],
  );
});
