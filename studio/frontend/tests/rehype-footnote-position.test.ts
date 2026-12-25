// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Streamdown } from "streamdown";

import { rehypeAutoDirection } from "../src/components/assistant-ui/rehype-auto-direction.ts";
import { rehypeFootnotePosition } from "../src/components/assistant-ui/rehype-footnote-position.ts";
import { withDataImageSupport } from "../src/lib/markdown-data-images.ts";

type Seen = { children?: ReactNode; node?: { position?: unknown } };

// What Streamdown compares to decide on a redraw: the positions of the notes section and its list.
function notePositions(markdown: string): string[] {
  const seen: string[] = [];
  const spy = (tag: string) => (props: Seen) => {
    seen.push(`${tag} ${JSON.stringify(props.node?.position)}`);
    return createElement(tag, null, props.children);
  };
  renderToStaticMarkup(
    createElement(Streamdown, {
      mode: "static",
      children: markdown,
      parseMarkdownIntoBlocksFn: (text: string) => [text],
      components: { section: spy("section"), ol: spy("ol") },
      rehypePlugins: withDataImageSupport({}, [
        rehypeAutoDirection,
        rehypeFootnotePosition,
      ]),
    }),
  );
  return seen;
}

test("the notes section moves with every character a streamed note gains", () => {
  for (const before of [
    "A claim[^1].\n\n",
    "```js\nconst re = /[^a-z]/;\n```\n\n- A claim[^1]\n\n",
    "| a |\n| --- |\n| A claim[^1] |\n\n",
    // The growing note is the first in the list, not the last.
    "One[^1], two[^2].\n\n[^2]: Done.\n",
  ]) {
    const note = "[^1]: The note\n    has `two` lines.";
    let previous: string[] = [];
    for (let length = "[^1]: T".length; length <= note.length; length += 1) {
      if (/\s$/.test(note.slice(0, length))) continue;
      const now = notePositions(before + note.slice(0, length));
      assert.equal(now.length, 2, before);
      for (const [index, position] of now.entries()) {
        assert.notEqual(position, previous[index], note.slice(0, length));
      }
      previous = now;
    }
  }
});

test("chat replies use the plugin", () => {
  const source = readFileSync(
    new URL("../src/components/assistant-ui/markdown-text.tsx", import.meta.url),
    "utf8",
  );
  assert.match(source, /rehypeAutoDirection,\s+rehypeFootnotePosition,/);
});
