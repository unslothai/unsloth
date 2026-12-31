// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

// The module imports a sibling extensionless, as vite resolves.
register("./bundler-resolver.mjs", import.meta.url);
const { replySourceMarkdown } = await import(
  "../src/features/chat/utils/reply-source-markdown.ts"
);

const fileSearch = (rows: { filename: string; text: string; page?: number }[], first = 1) => ({
  type: "tool-call",
  toolCallId: "call_files",
  toolName: "search_knowledge_base",
  args: { query: "How much is the deposit?" },
  result: `${rows
    .map((row, i) => `<chunk id="${first + i}" source="${row.filename}">\n${row.text}\n</chunk>`)
    .join("\n\n")}\n__RAG_SOURCES__:${JSON.stringify(
    rows.map((row, i) => ({ citationId: first + i, chunkId: `c${i}`, documentId: `d${i}`, page: null, ...row })),
  )}`,
});

const reply = [
  { type: "reasoning", text: "the docs pin it to 3.1" },
  {
    type: "tool-call",
    toolCallId: "call_1",
    toolName: "web_search",
    argsText: '{"query":"pin version"}',
    args: { query: "pin version" },
    result: { answer: "3.1" },
  },
  { type: "text", text: "Pin it to 3.1." },
  {
    type: "source",
    sourceType: "url",
    id: "s1",
    url: "https://example.com/changelog",
    title: "Changelog",
  },
];

test("a saved reply keeps the work behind it, not just its prose", () => {
  const markdown = replySourceMarkdown(reply);
  assert.match(markdown, /Pin it to 3\.1\./);
  assert.match(markdown, /web_search/, "the tool call is missing");
  assert.match(markdown, /pin version/, "the tool arguments are missing");
  assert.match(markdown, /3\.1/, "the tool result is missing");
  assert.match(markdown, /the docs pin it to 3\.1/, "the reasoning is missing");
  assert.match(markdown, /example\.com\/changelog/, "the citation is missing");
});

test("a saved reply numbers its source marks and keeps code as written", () => {
  assert.equal(
    replySourceMarkdown([{ type: "text", text: "Use `values[source:3]`. Rent 【source:2】." }]),
    "Use `values[source:3]`. Rent [2].",
  );
});

test("a reply that is only a tool call still has something to save", () => {
  const markdown = replySourceMarkdown([
    {
      type: "tool-call",
      toolCallId: "call_2",
      toolName: "generate_image",
      argsText: '{"prompt":"a red bus"}',
      args: { prompt: "a red bus" },
      result: { url: "sandbox:/bus.png" },
    },
  ]);
  assert.ok(
    markdown.trim().length > 0,
    "a tool-only reply is still reported as having no content to save",
  );
  assert.match(markdown, /generate_image/);
});

test("a tool result is normalised the way the whole-chat save normalises it", () => {
  const markdown = replySourceMarkdown(
    [
      {
        type: "tool-call",
        toolCallId: "call_3",
        toolName: "read_file",
        argsText: "{}",
        args: {},
        result: { raw: "unreadable" },
      },
    ],
    () => "the model saw this",
  );
  assert.match(markdown, /the model saw this/);
});

test("a saved reply names the files it searched, with their citation numbers, without copying them", () => {
  const markdown = replySourceMarkdown([
    ...reply,
    fileSearch(
      [
        { filename: "Mietvertrag_für_Müller.docx", text: "The deposit is 1200 euros." },
        { filename: "租赁 [2027].pdf", text: "The rent is 950 euros.", page: 3 },
      ],
      4,
    ),
    { type: "text", text: "You pay 1200 euros. [4]" },
  ]);
  assert.match(markdown, /You pay 1200 euros\. \[4\]/);
  assert.match(markdown, /How much is the deposit\?/, "the question to the files is missing");
  assert.match(markdown, /\[4\] Mietvertrag_für_Müller\.docx\n\[5\] 租赁 \[2027\]\.pdf · p\.3/);
  assert.doesNotMatch(markdown, /The deposit is|The rent is|<chunk|__RAG_SOURCES__/);
  assert.ok(markdown.startsWith(replySourceMarkdown(reply)), "the rest of the reply changed");
});

test("a search that found an older saved reply, passages and all, is not copied either", () => {
  const older = `result:\n${fileSearch([{ filename: "lease.md", text: "The deposit is 1200 euros." }]).result}`;
  const markdown = replySourceMarkdown([
    fileSearch([{ filename: "Flat - reply.md", text: older }, { filename: "lease.md", text: "The rent is 950 euros." }]),
    { type: "text", text: "950 euros. [2]" },
  ]);
  assert.match(markdown, /\[1\] Flat - reply\.md\n\[2\] lease\.md/);
  assert.doesNotMatch(markdown, /The deposit is|The rent is|__RAG_SOURCES__/);
});

test("text of a file the project does not hold stays in the saved reply", () => {
  const search = fileSearch([
    { filename: "lease.md", text: "The rent is 950 euros." },
    { filename: "only-in-chat.txt", text: "Keys are with Lena." },
  ]);
  const mixed = replySourceMarkdown([search], undefined, new Set(["d1"]));
  assert.match(mixed, /\[1\] lease\.md\n\[2\] only-in-chat\.txt\nKeys are with Lena\./);
  assert.doesNotMatch(mixed, /950/);
  const outside = replySourceMarkdown([search], undefined, new Set(["d0", "d1"]));
  assert.ok(outside.includes(search.result), "a search of other files is saved as before");
});

test("a file search that found nothing keeps its message", () => {
  const nothing = "No matching chunks were found in the knowledge base.";
  assert.ok(replySourceMarkdown([{ ...fileSearch([]), result: nothing }]).includes(nothing));
});

test("the reply action saves through this conversion", async () => {
  const src = await readSrcAsync("components/assistant-ui/thread.tsx");
  const marker = src.indexOf('{t("messageActions.saveToProjectSources")}');
  assert.ok(marker > 0, "the reply action is gone or was renamed");
  const handler = src.slice(
    src.lastIndexOf("<ActionBarMorePrimitive.Item", marker),
    marker,
  );
  assert.match(
    handler,
    /replySourceMarkdown\(\s*content,\s*toolResultModelText,\s*await filesOutsideProject\(thread\.projectId, \[\{ content \}\]\)/,
    "the reply is uploaded without rendering its non-text parts",
  );
  assert.ok(
    !/aui\.message\(\)\.getCopyText\(\)/.test(handler),
    "the reply is still saved as text parts alone",
  );
});
