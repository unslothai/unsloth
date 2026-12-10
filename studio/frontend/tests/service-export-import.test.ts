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

const chatGPTUserTurns = (turns: unknown[]) => {
  const mapping: Record<string, unknown> = { root: node("root", null, null) };
  let parent = "root";
  turns.forEach((turn, index) => {
    mapping[`u${index}`] = node(`u${index}`, parent, { author: { role: "user" }, ...(turn as object) });
    parent = `u${index}`;
  });
  return serviceExportToRecord({ title: "Files", current_node: parent, mapping })?.messages;
};

const imagePart = { content_type: "image_asset_pointer", asset_pointer: "file-service://file-1" };

test("a ChatGPT turn that is only a photo or a file is kept under the file's name", () => {
  assert.deepEqual(
    chatGPTUserTurns([
      {
        content: { content_type: "multimodal_text", parts: [imagePart] },
        metadata: { attachments: [{ id: "file-1", name: "ticket.png", mime_type: "image/png" }] },
      },
      {
        content: { content_type: "text", parts: [""] },
        metadata: { attachments: [{ id: "file-2", name: "q3-report.pdf" }, { id: "file-3", name: "notes.txt" }] },
      },
      { content: { content_type: "multimodal_text", parts: [imagePart] } },
      {
        content: { content_type: "multimodal_text", parts: [imagePart, "What is in this photo?"] },
        metadata: { attachments: [{ id: "file-1", name: "cat.jpg" }] },
      },
    ]),
    [
      { role: "user", content: "ticket.png" },
      { role: "user", content: "q3-report.pdf\n\nnotes.txt" },
      { role: "user", content: "Image" },
      { role: "user", content: "What is in this photo?\n\ncat.jpg" },
    ],
  );
});

test("a ChatGPT turn with no text and no file is still left out", () => {
  assert.deepEqual(
    chatGPTUserTurns([
      { content: { content_type: "text", parts: [""] } },
      { content: { content_type: "text", parts: ["Hello"] }, metadata: { attachments: [] } },
      {
        content: { content_type: "text", parts: [""] },
        metadata: { is_visually_hidden_from_conversation: true, attachments: [{ id: "file-9", name: "hidden.txt" }] },
      },
    ]),
    [{ role: "user", content: "Hello" }],
  );
});

test("a Claude turn that is only a photo or a file is kept under the file's name", () => {
  const human = (fields: object) => ({ sender: "human", text: "", ...fields });
  const record = serviceExportToRecord({
    uuid: "c2",
    name: "Files",
    chat_messages: [
      human({ files: [{ file_name: "ticket.jpg" }] }),
      human({ attachments: [{ file_name: "scan.pdf", extracted_content: "" }] }),
      human({ text: "What is in this photo?", files: [{ file_name: "cat.jpg" }, { file_name: "dog.jpg" }] }),
      human({
        attachments: [{ file_name: "notes.pdf", extracted_content: "Line one" }],
        files: [{ file_name: "notes.pdf" }, { file_name: "chart.png" }],
      }),
      human({}),
    ],
  });
  assert.deepEqual(record?.messages, [
    { role: "user", content: "ticket.jpg" },
    { role: "user", content: "scan.pdf" },
    { role: "user", content: "What is in this photo?\n\ncat.jpg\n\ndog.jpg" },
    { role: "user", content: "notes.pdf:\n\nLine one\n\nchart.png" },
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
