// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { strToU8, zipSync } from "fflate";
import { serviceExportToRecord } from "../src/features/chat/utils/service-export-import.ts";
import { zipEntries } from "../src/features/chat/utils/zip-entries.ts";

const node = (id: string, parent: string | null, message: unknown) => ({
  id,
  parent,
  children: [],
  message,
});

test("a ChatGPT export keeps the branch the user last saw, with its tool calls", () => {
  const record = serviceExportToRecord({
    title: "Plot it",
    create_time: 1_760_000_000.5,
    current_node: "a2",
    mapping: {
      root: node("root", null, null),
      sys: node("sys", "root", {
        author: { role: "system" },
        content: { content_type: "text", parts: [""] },
      }),
      u1: node("u1", "sys", {
        author: { role: "user" },
        content: { content_type: "text", parts: ["Plot x squared"] },
      }),
      old: node("old", "u1", {
        author: { role: "assistant" },
        recipient: "all",
        content: { content_type: "text", parts: ["Regenerated away"] },
      }),
      think: node("think", "u1", {
        author: { role: "assistant" },
        content: { content_type: "thoughts", thoughts: [{ summary: "Plan", content: "Use matplotlib" }] },
      }),
      code: node("code", "think", {
        id: "code",
        author: { role: "assistant" },
        recipient: "python",
        content: { content_type: "code", text: "plot(x**2)" },
      }),
      out: node("out", "code", {
        author: { role: "tool", name: "python" },
        content: { content_type: "execution_output", text: "ok" },
      }),
      a2: node("a2", "out", {
        author: { role: "assistant" },
        recipient: "all",
        content: { content_type: "text", parts: ["Done \ue200cite\ue202turn0search0\ue201here."] },
      }),
    },
  });
  assert.ok(record);
  assert.equal(record.title, "Plot it");
  assert.equal(record.created_at, 1_760_000_000_500);
  assert.deepEqual(record.messages, [
    { role: "user", content: "Plot x squared" },
    {
      role: "assistant",
      content: [{ type: "reasoning", text: "Use matplotlib" }],
      tool_calls: [
        { id: "code", function: { name: "python", arguments: JSON.stringify({ code: "plot(x**2)" }) } },
      ],
    },
    { role: "tool", tool_call_id: "code", content: "ok" },
    { role: "assistant", content: [{ type: "text", text: "Done here." }] },
  ]);
});

test("a Claude export reads thinking, tools, attachments and the latest branch", () => {
  const record = serviceExportToRecord({
    uuid: "c1",
    name: "Search it",
    created_at: "2026-08-01T10:00:00Z",
    chat_messages: [
      {
        uuid: "m1",
        parent_message_uuid: "00000000-0000-4000-8000-000000000000",
        sender: "human",
        text: "Summarize",
        content: [{ type: "text", text: "Summarize" }],
        attachments: [{ file_name: "notes.txt", extracted_content: "Line one" }],
      },
      {
        uuid: "m2",
        parent_message_uuid: "m1",
        sender: "assistant",
        content: [{ type: "text", text: "Retried away" }],
      },
      {
        uuid: "m3",
        parent_message_uuid: "m1",
        sender: "assistant",
        content: [
          { type: "thinking", thinking: "Need the web" },
          { type: "tool_use", id: "t1", name: "web_search", input: { query: "notes" } },
          { type: "tool_result", tool_use_id: "t1", content: [{ type: "text", text: "3 hits" }] },
          { type: "text", text: "Here is the summary." },
        ],
      },
    ],
  });
  assert.ok(record);
  assert.equal(record.title, "Search it");
  assert.equal(record.created_at, Date.parse("2026-08-01T10:00:00Z"));
  assert.deepEqual(record.messages, [
    { role: "user", content: "Summarize\n\nnotes.txt:\n\nLine one" },
    {
      role: "assistant",
      content: [{ type: "reasoning", text: "Need the web" }],
      tool_calls: [
        { id: "t1", function: { name: "web_search", arguments: JSON.stringify({ query: "notes" }) } },
      ],
    },
    { role: "tool", tool_call_id: "t1", content: "3 hits" },
    { role: "assistant", content: [{ type: "text", text: "Here is the summary." }] },
  ]);
});

test("other records are left to the existing readers", () => {
  assert.equal(serviceExportToRecord({ messages: [{ role: "user", content: "hi" }] }), null);
  assert.equal(serviceExportToRecord([1, 2]), null);
});

test("a zip streams only its chat files, in small reads", async () => {
  const archive = zipSync({
    "conversations.json": strToU8('[{"title":"a"}]'),
    "file-photo.png": new Uint8Array(4096),
    "nested/chat.md": strToU8("# hi"),
  });
  async function* pieces() {
    for (let at = 0; at < archive.length; at += 7) yield archive.slice(at, at + 7);
  }
  const seen: Array<[string, string]> = [];
  for await (const entry of zipEntries(pieces(), (name) => /\.(json|md)$/.test(name))) {
    let text = "";
    for await (const chunk of entry.data) text += new TextDecoder().decode(chunk);
    seen.push([entry.name, text]);
  }
  assert.deepEqual(seen, [
    ["conversations.json", '[{"title":"a"}]'],
    ["nested/chat.md", "# hi"],
  ]);
});
