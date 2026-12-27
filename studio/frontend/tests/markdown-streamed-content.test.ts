// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as React from "react";
import { createRoot } from "react-dom/client";
import * as jsxRuntime from "react/jsx-runtime";
import * as streamdown from "streamdown";
import type { StreamdownProps } from "streamdown";
import { createCodePlugin } from "../src/components/assistant-ui/code-plugin.ts";
import * as codeThemes from "../src/components/assistant-ui/code-themes.ts";
import { rehypeAutoDirection } from "../src/components/assistant-ui/rehype-auto-direction.ts";
import {
  IncrementalMarkdownCache,
  markdownRenderKey,
  parseMarkdownIntoRenderableBlocks,
} from "../src/components/assistant-ui/streaming-render-schedule.ts";
import {
  withDataImageSupport,
  withLiteralUnknownTags,
} from "../src/lib/markdown-data-images.ts";
import * as rehypeContentPosition from "../src/lib/rehype-content-position.ts";
import * as utils from "../src/lib/utils.ts";
import type * as CodeSourceViewModule from "../src/components/code-source-view.tsx";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { act, createElement } = React;
const { Streamdown } = streamdown;
const REPLY_PLUGINS = withDataImageSupport({}, [rehypeAutoDirection]);
const PREVIEW_PLUGINS = withLiteralUnknownTags();

function mount() {
  const container = createContainer();
  const root = createRoot(container as unknown as Element);
  return {
    container,
    show: (props: StreamdownProps & { key?: string }) =>
      act(() => root.render(createElement(Streamdown, { controls: false, ...props }))),
  };
}

// The way markdown-text.tsx renders a running and a finished reply.
function reply(components?: StreamdownProps["components"]) {
  const cache = new IncrementalMarkdownCache();
  const { container, show } = mount();
  return (text: string, isStreaming: boolean) => {
    const live = isStreaming ? cache.update(text) : null;
    show({
      key: `${cache.renderGeneration}:${markdownRenderKey(text)}`,
      parseIncompleteMarkdown: !live,
      parseMarkdownIntoBlocksFn: live?.parseMarkdownIntoBlocks ?? parseMarkdownIntoRenderableBlocks,
      isAnimating: isStreaming,
      rehypePlugins: REPLY_PLUGINS,
      components,
      children: live?.markdown ?? text,
    });
    return container;
  };
}

function stream(text: string, step: number) {
  const render = reply();
  for (let end = step; end < text.length + step; end += step) render(text.slice(0, end), true);
  return render(text, false);
}

const REPLIES: Record<string, string> = {
  "a footnote at the end": "A claim[^1] here.\n\n[^1]: The note has quite a few words, and *then* it ends here.\n",
  "two footnotes": "One[^a] two[^b].\n\n[^a]: First note text.\n[^b]: Second note text.\n    It goes on.\n\n    - with a list\n",
  "a footnote in the middle": "One[^a].\n\n[^a]: The note text is long.\n\nMore text, and the note again[^a] at the end.\n",
  "a footnote written first": "[^a]: The note comes first.\n\nThen the claim[^a].\n",
  "a list that turns loose": "- [ ] first item\n\n- [x] second item\n\n  with a second paragraph\n",
  "a table with aligned columns": "| Item | Price |\n|:---:|---:|\n| one | 10 |\n| two | 200 |\n",
  "an HTML table on one line": "<table><tr><td>one cell</td></tr><tr><td>two cells</td></tr></table>\n\nText after it.\n",
};

for (const [name, text] of Object.entries(REPLIES)) {
  test(`a streamed reply ends like the same reply drawn at once: ${name}`, () => {
    const whole = reply()(text, false).html;
    for (const step of [1, 3, 7, 13]) assert.equal(stream(text, step).html, whole, `step ${step}`);
  });
}

test("finishing a reply with footnotes keeps its elements", () => {
  const text = "A claim[^1] here.\n\n[^1]: The note has quite a few words.\n";
  const render = reply();
  for (let end = 1; end < text.length; end += 1) render(text.slice(0, end), true);
  const running = render(text, true).firstChild?.childNodes.at(-1);
  assert.ok(running);
  assert.equal(render(text, false).firstChild?.childNodes.at(-1), running);
});

test("finished parts of a streamed block are not drawn again", () => {
  let draws = 0;
  const render = reply({
    code: ({ children }) => {
      draws += 1;
      return createElement("code", null, children);
    },
  });
  const start = "- first with `code`\n- second";
  render(start, true);
  const before = draws;
  assert.ok(before > 0);
  for (const more of [" item", " item keeps", " item keeps growing"]) render(start + more, true);
  assert.equal(draws, before);
});

test("a preview shows an edit that keeps the length", () => {
  const { container, show } = mount();
  const preview = (children: string) =>
    show({ mode: "static", rehypePlugins: PREVIEW_PLUGINS, children });
  preview("The cat sat.\n\n- **one** item\n");
  preview("The dog sat.\n\n- **two** item\n");
  assert.match(container.textContent, /The dog sat\.\s*two item/);
});

test("an open code file shows an edit that keeps its length", async () => {
  const { CodeSourceView } = loadWithStubs<typeof CodeSourceViewModule>(
    new URL("../src/components/code-source-view.tsx", import.meta.url),
    {
      react: React,
      "react/jsx-runtime": jsxRuntime,
      streamdown,
      "@/components/assistant-ui/code-plugin": { createCodePlugin },
      "@/components/assistant-ui/code-themes": codeThemes,
      "@/lib/rehype-content-position": rehypeContentPosition,
      "@/lib/utils": utils,
    },
  );
  const lines = Array.from({ length: 2000 }, (_, index) => `value_${index} = ${index}\n`).join("");
  const container = createContainer();
  const root = createRoot(container as unknown as Element);
  for (const port of ["8000", "9000"]) {
    const code = `${lines}port = ${port}`;
    await act(async () => root.render(createElement(CodeSourceView, { code, language: "text" })));
    for (let tries = 0; tries < 100 && !container.textContent.includes(`port = ${port}`); tries += 1) {
      await act(() => new Promise((resolve) => setTimeout(resolve, 20)));
    }
    assert.ok(container.textContent.includes(`port = ${port}`), `shows port ${port}`);
  }
});
