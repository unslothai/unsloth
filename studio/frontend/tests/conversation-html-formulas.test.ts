// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";

import {
  buildConversationHtmlBody,
  buildConversationHtmlDocument,
  markdownToHtml,
} from "../src/features/chat/utils/conversation-html.ts";
import { renderConversationBlocks } from "../src/features/chat/utils/conversation-markdown.ts";
import { embedFormulaFonts } from "../src/features/chat/utils/formula-css.ts";

const TEX_PATTERN = /<annotation encoding="application\/x-tex">([\s\S]*?)<\/annotation>/g;
const decode = (html: string) =>
  html
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&#39;", "'")
    .replaceAll("&#x27;", "'")
    .replaceAll("&amp;", "&");
const drawn = (markdown: string) =>
  [...markdownToHtml(markdown, true).matchAll(TEX_PATTERN)].map(([, tex]) => decode(tex).trim());
const written = (markdown: string) =>
  decode(markdownToHtml(markdown).replace(/<[^>]+>/g, "")).trim();

test("formulas are drawn in HTML from the whole TeX, whichever delimiters the reply used", () => {
  for (const [markdown, tex] of [
    [String.raw`$$\begin{pmatrix} a & b \\ c & d \end{pmatrix}$$`, String.raw`\begin{pmatrix} a & b \\ c & d \end{pmatrix}`],
    [String.raw`$\hat{y}_{i} * w_{j} - \sum_{k} x_{k} * z$`, String.raw`\hat{y}_{i} * w_{j} - \sum_{k} x_{k} * z`],
    [String.raw`the set $\{1, \dots, n\}$`, String.raw`\{1, \dots, n\}`],
    [String.raw`\( x_1 \)`, "x_1"],
    [String.raw`\[ \sigma(x) = \frac{1}{1 + e^{-x}} \]`, String.raw`\sigma(x) = \frac{1}{1 + e^{-x}}`],
    [String.raw`escaped \$x^2\$`, "x^2"],
    ["$$\na < b\n$$", "a < b"],
    ["> $$\n> a \\\\\n> b\n> $$", "a \\\\\nb"],
    ["> \\[\n> a > b\n> \\]", "a > b"],
    ["1. Then\n\n   $$\n   x_1\n   $$", "x_1"],
    ["Assume \\[x\n> 0\\]", "x\n> 0"],
    ["> Assume \\[x\n> > 0\\]", "x\n> 0"],
    [String.raw`**$a_1 * b_2$**`, "a_1 * b_2"],
    [String.raw`[$z^2$](https://example.com)`, "z^2"],
    ["$x$\r\n\r\n\\(y\\)\r\n", "x"],
  ]) {
    assert.equal(drawn(markdown)[0], tex, markdown);
  }
  assert.deepEqual(drawn("| a | b |\n| --- | --- |\n| $x_i * y_i$ | $\\frac{a}{b}$ |"), ["x_i * y_i", "\\frac{a}{b}"]);
  assert.match(markdownToHtml("$$\nx\n$$", true), /class="katex-display"/);
  assert.doesNotMatch(markdownToHtml("so $x$ is", true), /katex-display/);
});

test("a formula on its own line gets no empty line after it", () => {
  const formula = (tex: string) =>
    `<span class="formula formula-display">\\[ ${tex} \\]</span>`;
  assert.equal(
    markdownToHtml("1. Subtract $5$\n   twice:\n   \\[ a = 1 \\]\n   \\[ b = 2 \\]\n   Done"),
    `<ol>\n<li>Subtract <span class="formula">$5$</span><br>twice:<br>${formula("a = 1")}${formula("b = 2")}Done</li>\n</ol>\n`,
  );
  assert.match(markdownToHtml("$$a = 1$$\n$$b = 2$$"), /1\$\$<\/span><br><span/);
});

test("formulas reach the PDF exactly as written", () => {
  for (const tex of [
    String.raw`$$\begin{pmatrix} a & b \\ c & d \end{pmatrix}$$`,
    String.raw`$\hat{y}_{i} * w_{j} - \sum_{k} x_{k} * z$`,
    String.raw`$\{1, 2\}$`,
    String.raw`\( x_1 \)`,
    String.raw`\[ \sigma(x) = \frac{1}{1 + e^{-x}} \]`,
    String.raw`\$x^2 < y\$`,
    "$$\n\\begin{aligned}\n  a &= b \\\\\n    &= c\n\\end{aligned}\n$$",
  ]) {
    assert.equal(written(tex), tex);
    if (!tex.includes("\n")) assert.equal(written(`before ${tex} after`), `before ${tex} after`);
  }
  assert.equal(written("> $$\n> a \\\\\n> b\n> $$"), "$$\na \\\\\nb\n$$");
  assert.doesNotMatch(markdownToHtml("$x$"), /katex/);
});

test("a formula KaTeX cannot draw stays as written", () => {
  for (const tex of [
    String.raw`$\frac{a}{$`,
    String.raw`$\notacommand{x} + 1$`,
    String.raw`$\href{https://example.com}{x_1 * y_1}$`,
    String.raw`$\includegraphics{https://example.com/a.png}$`,
    "$$ \\begin{aligned}\na &= b \\\\\n\\end{aligned} $$",
    "$$ x = 1\n$$",
    String.raw`\(\text{costs $5$} * a * b\)`,
  ]) {
    const html = markdownToHtml(tex, true);
    assert.doesNotMatch(html, /katex/, tex);
    assert.equal(decode(html.replace(/<[^>]+>/g, "")).trim(), tex);
  }
});

test("a reply cut off inside a formula keeps what follows it", () => {
  const html = markdownToHtml("$$\na \\\\ b\n\n**tool call:** `python`\n\nso $x_1$", true);
  assert.match(html, /\$\$\na \\\\ b/);
  assert.match(html, /<strong>tool call:<\/strong> <code>python<\/code>/);
  assert.match(html, /class="katex"/);
});

test("text the chat does not read as maths is unchanged", () => {
  const plain = [
    "It costs $5 and $10, or $1,000 to $2,000.",
    "Set $HOME and $PATH, then `echo $HOME`.",
    String.raw`Only \$20 and **\$30**.`,
    "```bash\necho $x_1 $y_1 \\(a\\)\n```",
    "    indented $x_1$",
    "`$x_1$` and ``\\(y\\)``",
    "[a](https://example.com/$a$b) https://example.com/$a$b",
    "<div>raw $5 and $6 \\(x\\)</div>",
    '<a title="$5 or $6">x</a>',
    "| a | b |\n| --- | --- |\n| $5 | $10 |",
  ];
  for (const text of plain) assert.doesNotMatch(markdownToHtml(text, true), /katex|formula/, text);
  const all = plain.join("\n\n");
  const parts = markdownToHtml(`${all}\n\n$q$\n`, true).split(/<p><span class="katex">.*<\/p>\n$/);
  assert.equal(parts.length, 2);
  assert.equal(parts[0], markdownToHtml(all));
});

test("labels Studio adds are not read as maths", () => {
  const labels = [
    { kind: "attachment", label: "[image attachment]" },
    { kind: "source", title: "[1706.03762] What is $x_1$ of $5?", url: "https://arxiv.org/abs/1706.03762" },
    { kind: "tool-call", name: "read", args: { "items[0]": "a", "$ref": "b\n$x_1$" } },
  ] as const;
  const html = markdownToHtml(renderConversationBlocks(labels, "html"), true);
  assert.doesNotMatch(html, /katex|formula/);
  for (const label of ["[image attachment]", ">[1706.03762] What is $x_1$ of $5?</a>", "items[0]:", "$ref:"]) {
    assert.ok(html.includes(label), label);
  }
  assert.match(renderConversationBlocks([labels[0]]), /^\\\[image attachment\\\]$/);
});

test("a formula beside a bare link stays out of its address", () => {
  assert.match(
    markdownToHtml("xhttps://example.com/$a$ b"),
    /<a href="https:\/\/example\.com\/" [^>]*>https:\/\/example\.com\/<\/a><span class="formula">\$a\$<\/span> b/,
  );
});

test("a formula cannot bring markup into the file", () => {
  for (const draw of [true, false]) {
    const html = markdownToHtml(
      '$\\text{<img src=x onerror="alert(1)">}$ $\\frac{<script>alert(1)</script>}{$ $\\htmlData{a=b}{x}$ \uE000 $\uE0000\uE000$',
      draw,
    );
    assert.doesNotMatch(html, /<img|<script|data-a/);
  }
});

test("typed messages keep their TeX as text", () => {
  const body = buildConversationHtmlBody([
    { title: "Chat", messages: [{ role: "user", content: "What is $x^2$ or \\(y\\)?" }] },
  ], true);
  assert.match(body, /<div class="content">What is \$x\^2\$ or \\\(y\\\)\?<\/div>/);
});

test("a file with formulas carries the fonts it uses and still loads nothing", async () => {
  const css = readFileSync(createRequire(import.meta.url).resolve("katex/dist/katex.min.css"), "utf8")
    .replace(/,url\([^)]*\) format\("(?:woff|truetype)"\)/g, "");
  const fonts = async (markdown: string) => {
    const loaded: string[] = [];
    const body = markdownToHtml(markdown, true);
    const page = buildConversationHtmlDocument(
      "Chat",
      body,
      await embedFormulaFonts(css, body, async (url) => {
        loaded.push(url.replace(/^fonts\/KaTeX_|\.woff2$/g, ""));
        return "data:font/woff2;base64,AAAA";
      }),
    );
    assert.match(page, /default-src 'none'; img-src data:; style-src 'unsafe-inline'; font-src data:"/);
    assert.deepEqual(page.match(/url\((?!data:)[^)]*\)/g), null);
    return loaded.sort();
  };
  assert.deepEqual(await fonts("$x_1$"), ["Main-Regular", "Math-Italic"]);
  assert.deepEqual(await fonts("$\\mathbf{A} \\in \\mathbb{R}$"), ["AMS-Regular", "Main-Bold", "Main-Regular"]);
  assert.doesNotMatch(buildConversationHtmlDocument("Chat", "<p>x</p>"), /font-src|KaTeX/);
});
