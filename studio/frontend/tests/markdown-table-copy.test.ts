// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createMathPlugin } from "@streamdown/math";
import { type DefaultTreeAdapterMap, parseFragment } from "parse5";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as streamdown from "streamdown";

import type * as MarkdownTableModule from "../src/components/assistant-ui/markdown-table.tsx";
import { type StubElement, loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

const { MarkdownTable } = loadWithStubs<typeof MarkdownTableModule>(
  new URL("../src/components/assistant-ui/markdown-table.tsx", import.meta.url),
  {
    react: {
      useContext: () => ({ isAnimating: false }),
      useLayoutEffect: () => {},
      useMemo: (make: () => unknown) => make(),
      useRef: (current: unknown) => ({ current }),
      useState: (value: unknown) => [value, () => {}],
    },
    "react/jsx-runtime": stubJsxRuntime(),
    streamdown,
    "@/components/ui/dialog": {},
    "@/i18n": { useLocale: () => "en", useT: () => (key: string) => key },
    "@/lib/copy-icon": {},
    "@/lib/expand-icons": {},
    "@/lib/toast": {},
    "@/lib/utils": { cn: (...names: unknown[]) => names.filter(Boolean).join(" ") },
    "react-dom": {},
    "./reply-shape-blocks": {},
    "./reply-shapes-context": { useReplyChoice: () => [false, () => {}] },
    "@hugeicons/core-free-icons": {},
    "@hugeicons/react": {},
  },
  { relativePassthrough: true },
);

type Child = FakeElement | string;

class FakeElement {
  parent: FakeElement | null = null;
  readonly name: string;
  readonly classes: string[];
  readonly nodes: Child[];
  readonly width: string | null;

  constructor(name: string, classes: string[], nodes: Child[], width: string | null = null) {
    this.width = width;
    this.name = name;
    this.classes = classes;
    this.nodes = nodes;
    for (const child of this.children) child.parent = this;
  }

  get children(): FakeElement[] {
    return this.nodes.filter((node) => typeof node !== "string");
  }
  get firstElementChild(): FakeElement | null {
    return this.children[0] ?? null;
  }
  get lastElementChild(): FakeElement | null {
    return this.children.at(-1) ?? null;
  }
  get previousElementSibling(): FakeElement | null {
    const siblings = this.parent?.children ?? [];
    return siblings[siblings.indexOf(this) - 1] ?? null;
  }
  get textContent(): string {
    return this.nodes.map((node) => (typeof node === "string" ? node : node.textContent)).join("");
  }

  getAttribute(name: string): string | null {
    return name === "width" ? this.width : null;
  }
  matches(selectors: string): boolean {
    return selectors
      .split(", ")
      .some((selector) => (selector.startsWith(".") ? this.classes.includes(selector.slice(1)) : this.name === selector));
  }
  inside(selector: string): boolean {
    return this.parent !== null && (this.parent.matches(selector) || this.parent.inside(selector));
  }
  descendants(): FakeElement[] {
    return this.children.flatMap((child) => [child, ...child.descendants()]);
  }
  querySelectorAll(selectors: string): FakeElement[] {
    const wanted = selectors.split(", ").map((selector) => selector.split(" "));
    return this.descendants().filter((element) =>
      wanted.some((path) => element.matches(path.at(-1)!) && path.slice(0, -1).every((part) => element.inside(part))),
    );
  }
  querySelector(selectors: string): FakeElement | null {
    return this.querySelectorAll(selectors)[0] ?? null;
  }

  append(text: string) {
    this.nodes.push(text);
  }
  prepend(child: Child) {
    this.nodes.unshift(child);
    if (typeof child !== "string") child.parent = this;
  }
  replaceWith(...texts: string[]) {
    const siblings = this.parent!.nodes;
    siblings.splice(siblings.indexOf(this), 1, ...texts);
  }
  remove() {
    this.replaceWith();
  }
  cloneNode(): FakeElement {
    return new FakeElement(
      this.name,
      this.classes,
      this.nodes.map((node) => (typeof node === "string" ? node : node.cloneNode())),
      this.width,
    );
  }
}

function fake(node: DefaultTreeAdapterMap["childNode"]): Child {
  if ("value" in node) return node.value;
  if (!("tagName" in node)) return "";
  const classes = node.attrs.find(({ name }) => name === "class")?.value.split(" ") ?? [];
  const width = node.attrs.find(({ name }) => name === "width")?.value ?? null;
  return new FakeElement(node.tagName, classes, node.childNodes.map(fake), width);
}

const math = createMathPlugin({ singleDollarTextMath: true });

const FORMATS = {
  CSV: (row: string[]) => streamdown.tableDataToCSV({ headers: [], rows: [row] }),
  TSV: (row: string[]) => streamdown.tableDataToTSV({ headers: [], rows: [row] }),
  Markdown: (row: string[]) =>
    streamdown.tableDataToMarkdown({ headers: ["Cell"], rows: [row] }).split("\n").at(-1),
};

function pick(format: keyof typeof FORMATS, ...cells: string[]) {
  const rows = cells.map((cell) => `| ${cell} |`).join("\n");
  const html = renderToStaticMarkup(
    createElement(streamdown.Streamdown, {
      mode: "static",
      plugins: { math },
      children: `| Cell |\n| --- |\n${rows}`,
    }),
  );
  const page = new FakeElement("div", [], parseFragment(html).childNodes.map(fake));
  const shown = page.textContent;

  const { props } = MarkdownTable({}) as unknown as StubElement;
  (props.ref as { current: unknown }).current = page;
  const actions = (props.children as StubElement[]).find(
    (child) => child.props.className === "aui-md-table-actions",
  )!.props as Record<string, ((event?: object) => void) | undefined>;

  actions.onClickCapture?.({ target: { textContent: format } });
  const read = streamdown.extractTableDataFromElement(page.querySelector("table") as unknown as HTMLElement);
  actions.onClick?.();
  assert.equal(page.textContent, shown, "the page is as it was after the click");

  return read.rows.map(FORMATS[format]);
}

test("a formula is copied once, as the page shows it", () => {
  const cases = {
    "$10$": "10",
    "$-12.5$": "-12.5",
    "$1{,}250$": '"1,250"',
    "$6.5 - 8.5$": "6.5-8.5",
    "$\\approx 0.5\\ \\text{mg/L}$": "≈0.5 mg/L",
    "TCP $\\rightarrow$ IP": "TCP → IP",
    "$O(n \\log n)$ or $\\max(1)$": "O(n log n) or max(1)",
    "$2\\sin x + \\ln\\ln n$": "2 sin x+ln ln n",
    "$180^\\circ\\text{C}$": "180°C",
    "$5\\quad 6$": "5 6",
    "$1\\!0$": "10",
    "$1\\kern{0pt}0$": "10",
    "$1\\kern{-2pt}0$": "10",
  };
  assert.deepEqual(pick("CSV", ...Object.keys(cases)), Object.values(cases));
});

test("powers, indices, fractions and roots keep the formula's own notation", () => {
  const formulas = ["x^2", "1.5 \\times 10^{-5}", "\\text{CO}_2", "\\frac{1}{2}", "\\sqrt{2}", "\\bar{x}", "22\\frac{1}{2}^\\circ", "{10^2}^\\circ", "25^{\\phantom{\\circ}}", "\\phantom{-}5", "\\cancel{10}"];
  assert.deepEqual(pick("CSV", ...formulas.map((formula) => `$${formula}$`)), formulas);
});

test("a line break in a cell stays readable in every format", () => {
  const cell = "9:00<br>10:30";
  assert.deepEqual(pick("CSV", cell), ['"9:00\n10:30"']);
  assert.deepEqual(pick("TSV", cell), ["9:00 10:30"]);
  assert.deepEqual(pick("Markdown", cell), ["| 9:00<br>10:30 |"]);
});

test("a table without formulas or line breaks is copied as before", () => {
  const cells = ["1,200", "**bold** and *italic*", "`x = 1`", "[link](https://example.com)", "a \\| b", "5 < 6 & 7"];
  assert.deepEqual(pick("TSV", ...cells), ["1,200", "bold and italic", "x = 1", "link", "a | b", "5 < 6 & 7"]);
});
