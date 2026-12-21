// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createMathPlugin } from "@streamdown/math";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Streamdown } from "streamdown";
import {
  findChatSnippetTarget,
  rehypeChatSnippets,
} from "../src/components/assistant-ui/chat-snippet-target.ts";
import { parseMarkdownIntoRenderableBlocks } from "../src/components/assistant-ui/streaming-render-schedule.ts";
import {
  collectChatFiles,
  extractCodeFences,
} from "../src/features/chat/lib/chat-files.ts";
import { withDataImageSupport } from "../src/lib/markdown-data-images.ts";

test("nested and identical snippets keep the Files menu's order through Markdown rendering", () => {
  const markdown = [
    "> - morning",
    ">",
    ">   ~~~python",
    ">   print(1)",
    ">   ~~~",
    "",
    "```python",
    "  ",
    "```",
    "",
    '<div data-chat-snippet=""><pre><code>raw HTML</code></pre></div>',
    "",
    "$$",
    "x+y",
    "$$",
    "",
    "    indented",
    "",
    "```mermaid",
    "graph TD;A-->B",
    "```",
    "",
    "```python",
    "print(1)",
    "```",
  ].join("\n");
  const files = extractCodeFences(markdown);
  assert.deepEqual(
    files.map((file) => file.source),
    ["print(1)", "indented", "graph TD;A-->B", "print(1)"],
  );
  const html = renderToStaticMarkup(
    createElement(Streamdown, {
      mode: "static",
      children: markdown,
      plugins: { math: createMathPlugin({ singleDollarTextMath: true }) },
      rehypePlugins: withDataImageSupport({}, [rehypeChatSnippets]),
    }),
  );
  const blocks = html.split('<div data-chat-snippet="">').slice(1);
  assert.equal(blocks.length, files.length);
  assert.match(blocks[0], /data-language="python"/);
  assert.match(blocks[1], /indented/);
  assert.match(blocks[2], /mermaid/);
  assert.match(blocks[3], /data-language="python"/);
});

test("footnote files jump to their rendered blocks in reference order; hidden notes and math produce no file", () => {
  const markdown = [
    "Notes [^two], [^one], and [^two] again.",
    "",
    "[^one]: First definition",
    "",
    "    ```js",
    "    first_note()",
    "    ```",
    "",
    "[^two]: Second definition",
    "",
    "    ```js",
    "    second_note()",
    "    ```",
    "",
    "[^hidden]: Unused definition",
    "",
    "    ```js",
    "    hidden_note()",
    "    ```",
    "",
    "$$",
    "x",
    "",
    "    a+b",
    "",
    "$$",
    "",
    "```py",
    "body_code()",
    "```",
  ].join("\n");
  const files = collectChatFiles([
    {
      id: "reply",
      role: "assistant",
      content: [{ type: "text", text: markdown }],
    },
  ]);
  assert.deepEqual(
    files.map((file) => [file.name, file.text]),
    [
      ["snippet.py", "body_code()"],
      ["snippet.js", "second_note()"],
      ["snippet-2.js", "first_note()"],
    ],
  );
  const html = renderToStaticMarkup(
    createElement(Streamdown, {
      mode: "streaming",
      children: markdown,
      parseMarkdownIntoBlocksFn: parseMarkdownIntoRenderableBlocks,
      plugins: { math: createMathPlugin({ singleDollarTextMath: true }) },
      rehypePlugins: withDataImageSupport({}, [rehypeChatSnippets]),
    }),
  );
  const blocks = html.split('<div data-chat-snippet="">').slice(1);
  const part = { querySelectorAll: () => blocks };
  const message = { querySelector: () => part } as unknown as HTMLElement;
  for (const file of files) {
    const location = file.location;
    assert.ok(file.text && location && "blockIndex" in location);
    const target = findChatSnippetTarget(
      message,
      location.partIndex,
      location.blockIndex,
      location.blockCount,
    );
    assert.ok(String(target).includes(file.text));
  }
});

test("a partial render falls back to the relevant text part rather than another snippet", () => {
  const blocks = [{}, {}];
  const part = { querySelectorAll: () => blocks };
  const message = {
    querySelector: (selector: string) =>
      selector === '[data-chat-text-part="3"]' ? part : null,
  } as unknown as HTMLElement;
  assert.equal(findChatSnippetTarget(message, 3, 1, 2), blocks[1]);
  assert.equal(findChatSnippetTarget(message, 3, 1, 3), part);
  assert.equal(findChatSnippetTarget(message, 2, 1, 2), null);
});

test("code in an unused Unicode footnote stays hidden in both the reply and Files menu", () => {
  const markdown = [
    "Only the Python code should appear.",
    "",
    "[^来源.一]: note",
    "",
    "    ~~~js",
    "    hidden_note()",
    "    ~~~",
    "",
    "~~~py",
    "body_code()",
    "~~~",
  ].join("\n");
  assert.deepEqual(parseMarkdownIntoRenderableBlocks(markdown), [markdown]);
  assert.deepEqual(extractCodeFences(markdown), [
    { language: "py", source: "body_code()" },
  ]);
});
