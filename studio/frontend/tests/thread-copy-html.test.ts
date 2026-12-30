// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { type DefaultTreeAdapterMap, parseFragment } from "parse5";

import { richPasteMarkdown } from "../src/features/chat/utils/rich-paste.ts";
import { attachThreadFastCopy } from "../src/components/assistant-ui/thread-fast-copy.ts";

// A real browser and clipboard are driven by tests/studio/playwright_thread_fast_copy.py.
class FakeNode {
  parentElement: FakeNode | null = null;
  readonly nodeType: number;
  readonly nodeName: string;
  readonly childNodes: FakeNode[];
  readonly attributes: Record<string, string>;
  readonly data: string;

  constructor(name: string, attributes: Record<string, string>, childNodes: FakeNode[], data = "") {
    this.nodeType = name === "#text" ? 3 : 1;
    this.nodeName = name.toUpperCase();
    this.attributes = attributes;
    this.childNodes = childNodes;
    this.data = data;
    for (const child of childNodes) child.parentElement = this;
  }

  get tagName(): string {
    return this.nodeName;
  }
  get className(): string {
    return this.attributes.class ?? "";
  }
  get textContent(): string {
    return this.data + this.childNodes.map((node) => node.textContent).join("");
  }
  get all(): FakeNode[] {
    return this.childNodes.flatMap((node) => [node, ...node.all]);
  }
  getAttribute(name: string): string | null {
    return this.attributes[name] ?? null;
  }
  hasAttribute(name: string): boolean {
    return name in this.attributes;
  }
  contains(node: FakeNode | null): boolean {
    return node === this || (node !== null && this.contains(node.parentElement));
  }
  closest(): null {
    return null;
  }
  querySelector(): null {
    return null;
  }
  querySelectorAll(selector: string): FakeNode[] {
    return selector === "code > .block"
      ? this.all.filter(
          (node) => node.parentElement?.nodeName === "CODE" && node.className.split(" ").includes("block"),
        )
      : [];
  }
}

function build(node: DefaultTreeAdapterMap["childNode"]): FakeNode {
  if ("value" in node) return new FakeNode("#text", {}, [], node.value);
  if (!("tagName" in node)) return new FakeNode("#text", {}, []);
  return new FakeNode(
    node.tagName,
    Object.fromEntries(node.attrs.map(({ name, value }) => [name, value])),
    node.childNodes.map(build),
  );
}

const BLOCKS = /^(?:DIV|P|H\d|LI|OL|UL|PRE|TABLE|BLOCKQUOTE)$/;

function directionOf(node: FakeNode | null): string {
  if (!node) return "ltr";
  const { dir } = node.attributes;
  if (dir !== "auto") return dir ?? directionOf(node.parentElement);
  return /^\P{L}*[\u0590-\u08FF]/u.test(node.textContent) ? "rtl" : "ltr";
}

Object.assign(globalThis, {
  HTMLElement: FakeNode,
  getComputedStyle: (node: FakeNode) => ({
    display: /display: none/.test(node.attributes.style ?? "")
      ? "none"
      : BLOCKS.test(node.nodeName) || node.className === "block" ? "block" : "inline",
    visibility: "visible",
    userSelect: node.className === "select-none" ? "none" : "auto",
    whiteSpace: node.className.split(" ").includes("pre-wrap") ? "pre-wrap" : "normal",
    textTransform: "none",
    direction: directionOf(node),
  }),
});

type Point = [node: FakeNode, offset: number];

function at(root: FakeNode, words: string, end: boolean): Point {
  const node = root.all.find((one) => one.data.includes(words));
  assert.ok(node, words);
  return [node, node.data.indexOf(words) + (end ? words.length : 0)];
}

// An element as an end stands for the first or last text in it.
function fakeRange(texts: FakeNode[], start: Point, end: Point) {
  let shared = start[0];
  while (!shared.contains(end[0])) shared = shared.parentElement as FakeNode;
  const selected = () =>
    texts.slice(
      texts.findIndex((node) => start[0].contains(node)),
      texts.map((node) => end[0].contains(node)).lastIndexOf(true) + 1,
    );
  return {
    startContainer: start[0],
    startOffset: start[1],
    endContainer: end[0],
    endOffset: end[1],
    commonAncestorContainer: shared,
    cloneRange: () => fakeRange(texts, start, end),
    setStart(...point: Point) {
      start = point;
    },
    setEnd(...point: Point) {
      end = point;
    },
    intersectsNode: (node: FakeNode) => selected().some((text) => node.contains(text)),
    toString: () =>
      selected()
        .map((node) =>
          node.data.slice(
            node === start[0] ? start[1] : 0,
            node === end[0] ? end[1] : undefined,
          ),
        )
        .join(""),
  };
}

type Part = { from?: string; after?: string; to?: string; before?: string; shown?: string };

// `shown` is the plain text when it is not simply the words.
function copy(markup: string, { from, after, to, before, shown }: Part = {}) {
  const root = new FakeNode("div", {}, parseFragment(markup).childNodes.map(build));
  const first = from ?? after;
  const last = to ?? before;
  const picked = fakeRange(
    root.all.filter((node) => node.nodeType === 3),
    first === undefined ? [root, 0] : at(root, first, after !== undefined),
    last === undefined ? [root, root.childNodes.length] : at(root, last, to !== undefined),
  );
  let listener: (event: unknown) => void = () => {};
  const view = {
    __sbFastCopyMapped: true,
    getSelection: () => ({
      isCollapsed: false,
      rangeCount: 1,
      anchorNode: null,
      focusNode: null,
      getRangeAt: () => picked,
      toString: () => shown ?? String(picked),
    }),
  };
  attachThreadFastCopy({
    ownerDocument: { defaultView: view },
    contains: () => true,
    addEventListener: (_: string, added: typeof listener) => {
      listener = added;
    },
  } as unknown as HTMLElement);
  const written: Record<string, string> = {};
  listener({
    defaultPrevented: false,
    target: null,
    preventDefault() {},
    clipboardData: {
      setData: (format: string, data: string) => {
        written[format] = data;
      },
    },
  });
  return written;
}

const STEPS =
  '<ol start="1" class="list" data-streamdown="ordered-list"><li class="py-1"><span dir="auto">Mix.</span></li><li><span dir="auto">Read the <a href="https://example.com/?a=1&amp;b=2" class="link" target="_blank">guide</a>.</span></li><li>Wait <em>one</em> day.</li><li>Bake.</li></ol>';

test("copied steps keep their numbers and links, next to the same plain text", () => {
  assert.deepEqual(copy(STEPS, { from: "Read", to: "Bake." }), {
    "text/plain": "Read the guide.Wait one day.Bake.",
    "text/html":
      '<ol start="2"><li>Read the <a href="https://example.com/?a=1&amp;b=2">guide</a>.</li><li>Wait <em>one</em> day.</li><li>Bake.</li></ol>',
  });
});

test("a selection that starts at the end of a step takes the number of the next one", () => {
  for (const [start, html] of [
    ["", '<ol start="2"><li>Wait.</li><li>Bake.</li></ol>'],
    [' start="0"', "<ol><li>Wait.</li><li>Bake.</li></ol>"],
    [' start="7"', '<ol start="8"><li>Wait.</li><li>Bake.</li></ol>'],
  ]) {
    const list = `<ol${start}><li>Mix.</li><li>Wait.</li><li>Bake.</li></ol>`;
    assert.equal(copy(list, { after: "Mix.", to: "Bake." })["text/html"], html);
  }
});

test("steps that start at zero or below are pasted with their numbers", () => {
  assert.equal(pasted(copy('<ol start="0"><li>Mix.</li><li>Bake.</li></ol>')), "0. Mix.\n1. Bake.");
  assert.equal(pasted(copy('<ol start="-1"><li>Mix.</li><li>Bake.</li></ol>')), "-1. Mix.\n0. Bake.");
});

test("text written from right to left keeps its side", () => {
  const item = (words: string) => `<li><span dir="auto">${words}</span></li>`;
  const list = `<ol dir="rtl">${item("اخلط")}${item("Bake")}<li><p dir="auto">انتظر</p><ul dir="rtl">${item("يوم")}</ul></li></ol>`;
  assert.equal(
    copy(`<p dir="auto">Steps</p>${list}`)["text/html"],
    '<p>Steps</p><ol dir="rtl"><li>اخلط</li><li><span dir="ltr">Bake</span></li><li><p>انتظر</p><ul><li>يوم</li></ul></li></ol>',
  );
  assert.equal(
    copy(list, { from: "Bake", to: "يوم" })["text/html"],
    '<ol dir="rtl" start="2"><li><span dir="ltr">Bake</span></li><li><p>انتظر</p><ul><li>يوم</li></ul></li></ol>',
  );
  assert.equal(
    copy(list, { from: "انتظر", to: "يوم" })["text/html"],
    '<p dir="rtl">انتظر</p><ul dir="rtl"><li>يوم</li></ul>',
  );
  assert.deepEqual(Object.keys(copy('<p dir="auto">اخلط</p>')), ["text/plain"]);
});

test("an empty step keeps its number", () => {
  assert.equal(
    copy("<ol><li>Mix.</li><li></li><li>Bake.</li></ol>")["text/html"],
    "<ol><li>Mix.</li><li></li><li>Bake.</li></ol>",
  );
});

test("tables, headings, quotes, bold and code come without the page's styles and buttons", () => {
  const written = copy(
    '<h2 class="text-xl">Plan &amp; <span class="font-semibold" data-streamdown="strong">cost</span></h2>' +
      '<div class="wrapper"><div><table><thead><tr><th style="color: red">Item</th></tr></thead><tbody><tr><td colspan="2">Flour</td></tr></tbody></table></div><div><button title="Copy table"><svg></svg></button></div></div>' +
      '<blockquote><p dir="auto">Keep notes.</p></blockquote>' +
      '<div><span class="block">Bash</span></div><pre class="language-bash x"><code><span class="block"><span style="--c: red">cd a</span></span><span class="block">\n</span><span class="block">ls &lt;b&gt;</span></code></pre>' +
      '<img alt="A lake" src="blob:1"><hr>',
    { shown: "Plan & cost Item Flour Keep notes. Bash cd a ls <b> A lake" },
  );
  assert.equal(
    written["text/html"],
    "<h2>Plan &amp; <strong>cost</strong></h2>" +
      '<table><thead><tr><th>Item</th></tr></thead><tbody><tr><td colspan="2">Flour</td></tr></tbody></table>' +
      "<blockquote><p>Keep notes.</p></blockquote>" +
      '<div>Bash</div><pre><code class="language-bash">cd a\n\nls &lt;b&gt;</code></pre>' +
      "A lake<hr>",
  );
});

test("a space with an element of its own still parts two words", () => {
  for (const space of ["<code> </code>", "<span> </span>", "<em> </em>"]) {
    assert.equal(copy(`<p>left${space}<strong>right</strong></p>`)["text/html"], "<p>left <strong>right</strong></p>");
  }
});

test("line breaks a message was typed with stay", () => {
  const written = copy('<p class="pre-wrap">one\n  two</p><ul><li>a</li><li>b</li></ul>');
  assert.equal(written["text/html"], "<p>one<br>&nbsp;&nbsp;two</p><ul><li>a</li><li>b</li></ul>");
});

// What Studio's own message box makes of the copy.
const pasted = (written: Record<string, string>) =>
  richPasteMarkdown(
    { types: Object.keys(written), getData: (format) => written[format] ?? "" },
    (html) => new FakeNode("body", {}, parseFragment(html).childNodes.map(build)),
  );

test("spaces and tabs a message was typed with stay, with or without a line break", () => {
  const list = "<ul><li>a</li><li>b</li></ul>";
  for (const [typed, html] of [
    ["x    y", "x&nbsp;&nbsp;&nbsp;&nbsp;y"],
    ["x\ty", 'x<span style="white-space: pre">\t</span>y'],
    ["if ready:\n\twork()\n done", 'if ready:<br><span style="white-space: pre">\t</span>work()<br>&nbsp;done'],
  ]) {
    const written = copy(`<p class="pre-wrap">${typed}</p>${list}`);
    assert.equal(written["text/html"], `<p>${html}</p>${list}`);
    assert.equal(pasted(written), `${typed}\n\n- a\n- b`);
    assert.deepEqual(Object.keys(copy(`<p class="pre-wrap">${typed}</p>`)), ["text/plain"]);
  }
  assert.equal(copy(`<p>x    y</p>${list}`)["text/html"], `<p>x    y</p>${list}`);
});

const reasoningCode = (rows: string, edge = "aui-reasoning-code-first") =>
  `<div class="aui-reasoning-code-fragment ${edge}" data-language="python"><div class="aui-reasoning-code-lines pre-wrap"><code>${rows}</code></div></div>`;

test("code in the reasoning is copied as a code block", () => {
  const list = "<ul><li>a</li><li>b</li></ul>";
  const code = reasoningCode('<span>def f():\n<span class="inline">    return 1</span></span><span>\n\tpass</span>');
  const written = copy(list + code);
  assert.equal(
    written["text/html"],
    `${list}<pre><code class="language-python">def f():\n    return 1\n\tpass</code></pre>`,
  );
  assert.equal(pasted(written), "- a\n- b\n\n```python\ndef f():\n    return 1\n\tpass\n```");
  assert.equal(
    copy(list + code, { to: "    return" })["text/html"],
    `${list}<pre><code class="language-python">def f():\n    return</code></pre>`,
  );
  assert.deepEqual(Object.keys(copy(code, { from: "def", to: "pass" })), ["text/plain"]);
  // The rest of a long block, drawn apart.
  assert.deepEqual(Object.keys(copy(list + code + reasoningCode("<span>f()</span>", ""))), ["text/plain"]);
});

test("a list or table that long reasoning draws in pieces is copied as plain text only", () => {
  const steps = (mark: string) => `<div><ol><li>Mix.</li></ol></div><div><ol><li${mark}>Wait.</li><li>Bake.</li></ol></div>`;
  const table = "<table><tbody><tr><td>a</td><td>b</td></tr></tbody></table>";
  assert.deepEqual(Object.keys(copy(steps(' data-reasoning-list-continuation=""'))), ["text/plain"]);
  assert.deepEqual(Object.keys(copy(`${table}<div data-table-continuation="true">${table}</div>`)), ["text/plain"]);
  assert.ok(copy(steps(""))["text/html"]);
});

test("a code block the selection only touches leaves no empty block", () => {
  const code = '<pre><code><span class="block">a = 1</span><span class="block">b = 2</span></code></pre>';
  const list = "<ul><li>one</li><li>two</li></ul>";
  assert.equal(copy(code + list, { after: "b = 2", to: "two" })["text/html"], list);
  assert.equal(copy(list + code, { from: "one", before: "a = 1" })["text/html"], list);
  assert.deepEqual(Object.keys(copy(`<p>one</p>${code}`, { from: "one", before: "a = 1" })), ["text/plain"]);
});

test("part of a table keeps each value under its own column", () => {
  const table =
    "<table><thead><tr><th>Item</th><th>Price</th><th>Shop</th></tr></thead><tbody><tr><td>Flour</td><td>2</td><td>Mill</td></tr><tr><td>Salt</td><td>1</td><td>Mine</td></tr></tbody></table>";
  assert.equal(
    pasted(copy(table, { from: "Price", to: "1" })),
    "|  | Price | Shop |\n| --- | --- | --- |\n| Flour | 2 | Mill |\n| Salt | 1 |  |",
  );
  assert.equal(
    pasted(copy(table, { from: "Mill", to: "Salt" })),
    "|  |  | Mill |\n| --- | --- | --- |\n| Salt |  |  |",
  );
  assert.equal(
    copy(table.replace("<th>Item", '<th colspan="2">Item'), { from: "Shop", to: "2" })["text/html"],
    '<table><thead><tr><th colspan="2"></th><th></th><th>Shop</th></tr></thead><tbody><tr><td>Flour</td><td>2</td></tr></tbody></table>',
  );
  assert.equal(
    copy(table, { from: "Price", to: "Shop" })["text/html"],
    "<table><tr><th>Price</th><th>Shop</th></tr></table>",
  );
  assert.deepEqual(Object.keys(copy(table, { from: "Mill", before: "Salt" })), ["text/plain"]);
});

test("a selection plain text already holds is copied as plain text only", () => {
  const code = '<span class="block">a = 1</span><span class="block">b = 2</span>';
  const cells = "<table><tbody><tr><td>one cell</td></tr><tr><td>two</td></tr></tbody></table>";
  for (const [markup, part] of [
    ["<p>first</p><p>second</p>", {}],
    [STEPS, { from: "Mix.", to: "Mix." }],
    [STEPS, { from: "Mix.", before: "Read" }],
    ["<p>A <strong>bold word</strong> here</p>", { from: "bold", to: "word" }],
    [`<pre><code>${code}</code></pre>`, { from: "a = 1", to: "b = 2" }],
    [cells, { from: "one", to: "cell" }],
    [cells, { from: "one", before: "two" }],
  ] as [string, Part][]) {
    assert.deepEqual(Object.keys(copy(markup, part)), ["text/plain"], `${markup} ${JSON.stringify(part)}`);
  }
});

test("words the plain text does not have never reach the formatted copy", () => {
  const list = '<ul><li>a<span style="display: none">secret</span></li><li>b<span class="select-none">label</span></li></ul>';
  assert.equal(copy(list, { shown: "a\nb" })["text/html"], "<ul><li>a</li><li>b</li></ul>");
  assert.deepEqual(copy("<ul><li>a</li><li>b</li></ul>", { shown: "a" }), { "text/plain": "a" });
});

test("only web and mail addresses are copied as links", () => {
  const link = (href: string) => copy(`<p>See <a href="${href}">this</a></p>`)["text/html"];
  assert.equal(link("mailto:me@example.com"), '<p>See <a href="mailto:me@example.com">this</a></p>');
  assert.equal(link("/settings"), undefined);
  assert.equal(link("javascript:alert(1)"), undefined);
  assert.equal(copy('<p><a href="https://example.com">a long name</a></p>', { from: "long", to: "long" })["text/html"], '<a href="https://example.com">long</a>');
});
