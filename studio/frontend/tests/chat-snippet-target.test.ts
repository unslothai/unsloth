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
import { extractCodeFences } from "../src/features/chat/lib/chat-files.ts";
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
