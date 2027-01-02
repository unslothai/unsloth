// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createMathPlugin } from "@streamdown/math";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { defaultRemarkPlugins, Streamdown } from "streamdown";

import { preprocessLaTeX } from "../src/lib/latex.ts";
import { REPLY_REMARK_PLUGINS } from "../src/lib/remark-line-breaks.ts";
import { preprocessSentLaTeX, remarkTypedLineBreaks } from "../src/lib/typed-markdown.ts";
import { readSrc } from "./helpers/kit.ts";

const math = createMathPlugin({ singleDollarTextMath: true });
const render = (
  markdown: string,
  remarkPlugins = REPLY_REMARK_PLUGINS,
  mode: "static" | "streaming" = "static",
) =>
  renderToStaticMarkup(
    React.createElement(Streamdown, {
      mode,
      controls: false,
      plugins: { math },
      allowedTags: { "search-image": ["token"] },
      remarkPlugins,
      children: markdown,
    }),
  );
const breaks = (markdown: string) =>
  render(markdown).match(/<br\/?>/g)?.length ?? 0;

test("estimated prices in a reply keep both approximation marks", () => {
  const prices = [
    "~$15–~$25",
    "~£6-~£9",
    "~$100 per night (~$200 for two nights)",
    "~$85/day (~$255 for 3 days)",
  ];
  const markdown = prices.map((price) => `- Cost: ${price}`).join("\n");
  for (const mode of ["static", "streaming"] as const) {
    const source = preprocessLaTeX(markdown, mode === "streaming");
    const html = render(source, REPLY_REMARK_PLUGINS, mode);
    assert.doesNotMatch(html, /<del/);
    for (const price of prices) assert.ok(html.includes(price), html);
  }
});

test("a formatted message of one's own keeps both approximation marks too", () => {
  const typed = [...Object.values(defaultRemarkPlugins), remarkTypedLineBreaks];
  const html = render(preprocessSentLaTeX("hire ~$18–~$26 a day\n~£85 (~£255 for 3) and ~~$45~~"), typed);
  assert.match(html, /~\$18–~\$26 a day<br\/?>\s*~£85 \(~£255 for 3\)/);
  assert.equal(html.match(/<del/g)?.length, 1);
});

test("price corrections, code and math keep their normal formatting", () => {
  for (const reply of [
    "~Friday~ ~~$45~~ ~$55~. ~$45~$30 and ~$8 each.",
    "~~$15–~$25~~ and ~~$18–$26~~",
    "`~$15–~$25` and $x+y$",
    "5~10 and 10~20",
  ]) {
    const markdown = preprocessLaTeX(reply);
    assert.equal(
      render(markdown),
      render(markdown, Object.values(defaultRemarkPlugins)),
    );
  }
});

test("each line of a reply starts a new line", () => {
  assert.match(
    render("Kind regards,\n**Anna Miller**\r\n12 Hill Street"),
    /Kind regards,<br\/>\n<span[^>]*>Anna Miller<\/span><br\/>\n12 Hill Street/,
  );
  assert.match(render("$$20 - 5$$\n$$3x = 15$$"), /<\/span><br\/>\n<span/);
  for (const [markdown, count] of [
    ["- one\n  two\n- [x] three\n  four", 2],
    ["1. one\n\n   two\n   three", 1],
    ["> one\n> two\n> three", 2],
    ["[one\ntwo](https://example.com) and *three\nfour*", 2],
    ["https://example.com/a\nhttps://example.com/b", 1],
  ] as const) {
    assert.equal(breaks(markdown), count, markdown);
  }
});

test("a line that already ends is not broken twice", () => {
  assert.equal(breaks("one  \ntwo\\\nthree"), 2);
  assert.equal(breaks("one<br>\ntwo<BR />\nthree"), 2);
  assert.equal(breaks("**one<br>**\n*two **three<br/>***\nfour"), 2);
  assert.equal(
    breaks('Tower\n<search-image token="a"></search-image>\nBuilt in 1889'),
    1,
  );
  assert.equal(breaks("a line still being written\n"), 0);
});

test("code, tables, formulas and separate paragraphs stay as they were", () => {
  for (const markdown of [
    "one\n\ntwo",
    "# Title\none",
    "`one\ntwo`",
    "| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |",
    "one\n$$\na = 1\nb = 2\n$$\ntwo",
    "- one\n- two\n  - three",
    "<div>\none\ntwo\n</div>",
  ]) {
    const before = render(markdown, Object.values(defaultRemarkPlugins));
    assert.equal(render(markdown), before, markdown);
  }
});

test("chat replies and research reports keep line breaks, previews of files do not", () => {
  const drawn = (path: string, tag: string) =>
    readSrc(path).match(new RegExp(`<${tag}\\n[\\s\\S]*?\\n\\s*/?>`, "g")) ?? [];
  const replies = [
    ...drawn("components/assistant-ui/markdown-text.tsx", "Streamdown"),
    ...drawn("features/chat/components/research-message.tsx", "MarkdownPreview"),
  ];
  assert.equal(replies.length, 3);
  for (const reply of replies) {
    assert.match(reply, /remarkPlugins=\{REPLY_REMARK_PLUGINS\}/);
  }
  assert.match(
    readSrc("components/markdown/markdown-preview.tsx"),
    /remarkPlugins=\{remarkPlugins\}/,
  );
});
