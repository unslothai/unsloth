// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  buildConversationHtmlBody,
  buildConversationHtmlDocument,
  markdownToHtml,
} from "../src/features/chat/utils/conversation-html.ts";
import { replyModel } from "../src/features/chat/model-switch.ts";

const chat = (title: string, question: string, answer: string) => ({
  title,
  messages: [
    { role: "user", content: question },
    { role: "assistant", content: answer },
  ],
});

test("renders markdown with role sections", () => {
  const body = buildConversationHtmlBody([
    {
      title: "Chat",
      messages: [
        { role: "user", content: "What is 2+2?" },
        { role: "assistant", content: "**4**\n\n```python\nprint(4)\n```" },
        { role: "assistant", content: "   " },
      ],
    },
  ]);
  assert.match(body, /<section class="message user">/);
  assert.match(body, /<h3 class="role">User<\/h3>/);
  assert.match(body, /<strong>4<\/strong>/);
  assert.match(body, /<pre><code class="language-python">print\(4\)/);
  assert.equal(body.match(/<section/g)?.length, 2);
  assert.doesNotMatch(body, /conversation-title/);
});

test("user messages keep their text as typed", () => {
  const body = buildConversationHtmlBody([
    {
      title: "Chat",
      messages: [
        {
          role: "user",
          content:
            'class A:\n    def __init__(self, *args):\n        self.x = args[0] * 2\n# TODO remove this line\n<b>a,b</b>\n1,2',
        },
      ],
    },
  ]);
  assert.match(
    body,
    /<div class="content">class A:\n {4}def __init__\(self, \*args\):\n {8}self\.x = args\[0\] \* 2\n# TODO remove this line\n&lt;b&gt;a,b&lt;\/b&gt;\n1,2<\/div>/,
  );
  assert.doesNotMatch(body, /<strong>|<em>|<h1>|<p>|<b>/);
});

test("the system prompt keeps its text as typed", () => {
  const body = buildConversationHtmlBody([
    {
      title: "Chat",
      messages: [
        {
          role: "system",
          content:
            "# Rules\nOverride __init__ only.\n1) be brief\n2) cite <sources>",
        },
      ],
    },
  ]);
  assert.match(
    body,
    /<section class="message system">\n<h3 class="role">System<\/h3>\n<div class="content"># Rules\nOverride __init__ only\.\n1\) be brief\n2\) cite &lt;sources&gt;<\/div>/,
  );
  assert.doesNotMatch(body, /<strong>|<ol>|<h1>|<p>/);
});

test("a reply keeps the line breaks the model wrote", () => {
  assert.equal(
    markdownToHtml("Kind regards,\n**Anna Miller**\r\n12 Hill Street"),
    "<p>Kind regards,<br><strong>Anna Miller</strong><br>12 Hill Street</p>\n",
  );
  assert.equal(
    markdownToHtml("- Roses are red  \n  Violets are blue\n\n> one\n> two\n"),
    "<ul>\n<li>Roses are red<br>Violets are blue</li>\n</ul>\n<blockquote>\n<p>one<br>two</p>\n</blockquote>\n",
  );
  const blocks = markdownToHtml(
    "# Title\n```\na\nb\n```\n| A |\n| --- |\n| 1 |\n\n- x\n- y\n",
  );
  assert.doesNotMatch(blocks, /<br>/);
});

test("raw HTML from a model is shown as text, except the thinking wrapper", () => {
  const html = markdownToHtml(
    '<script>alert(1)</script>\n\n<img src=x onerror="alert(1)">\n\n<details>\n<summary>thinking</summary>\n\nhmm\n\n</details>',
  );
  assert.doesNotMatch(html, /<script|<img/);
  assert.match(html, /&lt;script&gt;/);
  assert.match(html, /<details>/);
  assert.match(html, /<summary>thinking<\/summary>/);
});

test("only safe links and inline data images survive", () => {
  const html = markdownToHtml(
    "[ok](https://example.com/a?b=1&c=2) [bad](javascript:alert(1)) ![remote](https://example.com/x.png) ![inline](data:image/png;base64,AAAA)",
  );
  assert.match(
    html,
    /<a href="https:\/\/example.com\/a\?b=1&amp;c=2" rel="noopener noreferrer">ok<\/a>/,
  );
  assert.doesNotMatch(html, /javascript:/);
  assert.match(html, /bad/);
  assert.doesNotMatch(html, /<img src="https/);
  assert.match(html, /\[remote\]/);
  assert.match(html, /<img src="data:image\/png;base64,AAAA" alt="inline">/);
});

test("several conversations get their own titles; empty ones are dropped", () => {
  const body = buildConversationHtmlBody([
    { title: "Model A <b>", messages: [{ role: "user", content: "hi" }] },
    { title: "Model B", messages: [{ role: "user", content: "hello" }] },
    { title: "Empty", messages: [] },
  ]);
  assert.match(body, /<h2 class="conversation-title">Model A &lt;b&gt;<\/h2>/);
  assert.match(body, /Model B/);
  assert.doesNotMatch(body, /Empty/);
  assert.equal(buildConversationHtmlBody([{ title: "x", messages: [] }]), "");
});

test("the document is standalone and locks out scripts and remote loads", () => {
  const doc = buildConversationHtmlDocument("A </title><script>", "<p>x</p>");
  assert.match(doc, /^<!doctype html>/);
  assert.match(
    doc,
    /Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'"/,
  );
  assert.match(doc, /<title>A &lt;\/title&gt;&lt;script&gt;<\/title>/);
  assert.match(doc, /<p>x<\/p>/);
});

test("each reply names the model that wrote it", () => {
  const body = buildConversationHtmlBody([
    {
      title: "Chat",
      messages: [
        { role: "user", content: "Compare" },
        { role: "assistant", content: "First", model: "gemma-4-E2B-it", quant: "UD-Q4_K_XL" },
        { role: "assistant", content: "Second", model: "gpt-5 <pro>" },
        { role: "assistant", content: "Unrecorded" },
      ],
    },
  ]);
  assert.match(body, /<h3 class="role model-name">gemma-4-E2B-it <span class="quant">UD-Q4_K_XL<\/span><\/h3>/);
  assert.match(body, /<h3 class="role model-name">gpt-5 &lt;pro&gt;<\/h3>/);
  assert.equal(body.match(/<h3 class="role">Assistant<\/h3>/g)?.length, 1);
  assert.match(body, /<h3 class="role">User<\/h3>/);
});

test("a reply is named as its details sheet names it, audio replies by their stamp", () => {
  const reply = (custom: Record<string, unknown>) => ({ id: "a", role: "assistant", metadata: { custom } });
  const stamp = { modelId: "unsloth/orpheus-3b-0.1-ft-GGUF", label: "orpheus-3b-0.1-ft" };
  assert.deepEqual(
    replyModel(reply({ modelStamp: stamp, responseDetails: { modelId: "x", modelLabel: "Qwen3-8B-GGUF" } })),
    { name: "Qwen3-8B-GGUF" },
  );
  assert.deepEqual(replyModel(reply({ responseDetails: { modelId: "x", modelLabel: "", responseModelId: "gpt-5" } })), { name: "gpt-5" });
  assert.deepEqual(replyModel(reply({ modelStamp: stamp })), { name: "orpheus-3b-0.1-ft" });
  assert.deepEqual(replyModel(reply({ modelStamp: { modelId: "unsloth/orpheus-3b-0.1-ft-GGUF" } })), { name: "unsloth/orpheus-3b-0.1-ft-GGUF" });
  assert.equal(replyModel(reply({})), undefined);
});

test("a GGUF reply carries its quant once, without the GGUF suffix the quant implies", () => {
  const reply = (custom: Record<string, unknown>) => ({ id: "a", role: "assistant", metadata: { custom } });
  const details = { modelId: "unsloth/gemma-4-E2B-it-GGUF", modelLabel: "gemma-4-E2B-it-GGUF" };
  const stamp = (ggufVariant: string) => ({ modelId: "unsloth/gemma-4-E2B-it-GGUF", ggufVariant });
  assert.deepEqual(
    replyModel(reply({ responseDetails: details, modelStamp: stamp("UD-Q4_K_XL") })),
    { name: "gemma-4-E2B-it", quant: "UD-Q4_K_XL" },
  );
  assert.deepEqual(replyModel(reply({ responseDetails: details, modelStamp: stamp("Q4_K_M") })), { name: "gemma-4-E2B-it", quant: "Q4_K_M" });
  assert.deepEqual(
    replyModel(reply({ responseDetails: { modelId: "x", modelLabel: "gemma-4-E2B-it-UD-Q4_K_XL" }, modelStamp: stamp("UD-Q4_K_XL") })),
    { name: "gemma-4-E2B-it-UD-Q4_K_XL" },
  );
  assert.deepEqual(replyModel(reply({ responseDetails: { modelId: "x", modelLabel: "Qwen3-0.6B" } })), { name: "Qwen3-0.6B" });
});

test("Arabic, Hebrew and Persian chats keep their reading order, as on the chat page", () => {
  const arabic = chat(
    "كم سعر PyCharm؟",
    "كم سعر PyCharm Pro؟",
    [
      "## سعر PyCharm",
      "يمكنك تثبيت Python أولًا.",
      "1. حمّل PyCharm\n2. English item\n   - Nested item",
      "> اقتباس من Windows",
      "| الاسم | Pro |\n| --- | --- |\n| خبز | 2 |",
      "```\nx = 'سعر'\n```",
      "- [x] `x` بند",
    ].join("\n\n"),
  );
  const body = buildConversationHtmlBody([arabic, chat("Hello", "Hi", "Hey")]);
  for (const part of [
    '<h2 class="conversation-title" dir="auto">كم',
    '<div class="content" dir="auto">كم',
    '<h2 dir="auto">سعر',
    '<p dir="auto">يمكنك',
    '<ol dir="rtl">\n<li><span dir="auto">حمّل PyCharm</span></li>',
    '<li><span dir="ltr">English item</span><ul dir="ltr">',
    '<blockquote dir="rtl">\n<p dir="auto">',
    '<th dir="auto">الاسم',
    '<td dir="auto">خبز',
    "<pre><code>x",
    '<ul dir="rtl">\n<li><input checked',
  ]) {
    assert.ok(body.includes(part), part);
  }
  assert.doesNotMatch(body.split("<hr>")[1], / dir=/);
  const page = buildConversationHtmlDocument("שלום Docker", body);
  assert.match(page, /<h1 dir="auto">שלום Docker<\/h1>/);
  assert.match(page, /pre, code, \.formula, \.katex \{ direction: ltr;/);
  assert.match(page, /\ntable \{ direction: ltr;/);
  assert.match(page, /\nli > :is\(p, .*text-align: match-parent;/);
});
