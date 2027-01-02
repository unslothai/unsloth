// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createMathPlugin } from "@streamdown/math";
import { type DefaultTreeAdapterMap, parseFragment } from "parse5";
import * as react from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import * as streamdown from "streamdown";

import type * as CitationChipModule from "../src/components/assistant-ui/citation-chip.tsx";
import { CITATION_REF_TAG, rehypeCitationRefs } from "../src/components/assistant-ui/citation-refs.ts";
import type * as MarkdownTableModule from "../src/components/assistant-ui/markdown-table.tsx";
import { type StubElement, loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

const { MarkdownTable } = loadWithStubs<typeof MarkdownTableModule>(
  new URL("../src/components/assistant-ui/markdown-table.tsx", import.meta.url),
  {
    react: {
      useContext: () => ({ isAnimating: false }),
      useLayoutEffect: () => {},
      useRef: (current: unknown) => ({ current }),
      useState: (value: unknown) => [value, () => {}],
    },
    "react/jsx-runtime": stubJsxRuntime(),
    streamdown,
    "@/components/ui/dialog": {},
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/copy-icon": {},
    "@/lib/expand-icons": {},
    "@hugeicons/core-free-icons": {},
    "@hugeicons/react": {},
  },
  { relativePassthrough: true },
);

const Shown = ({ children }: { children?: react.ReactNode }) => children;
const { CitationRef, CitationsProvider } = loadWithStubs<typeof CitationChipModule>(
  new URL("../src/components/assistant-ui/citation-chip.tsx", import.meta.url),
  {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@/components/ui/hover-card": { HoverCard: Shown, HoverCardTrigger: Shown, HoverCardContent: () => null },
    "@/features/rag": { RagDocumentTrigger: Shown },
    "@/lib/file-icon": {},
    "@assistant-ui/react": {},
    "./citation-refs": { supportingSentence: () => null },
    "./message-derived": { memoOnArray: (compute: unknown) => compute },
  },
  { relativePassthrough: true },
);
const passages = [1, 2].map((number) => ({ id: `${number}`, number, filename: "lease.pdf", text: "", documentId: "d" }));
const citations = { numbers: [1, 2], passages: [], byNumber: new Map(passages.map((passage) => [passage.number, passage])) };

type Child = FakeElement | string;

class FakeElement {
  parent: FakeElement | null = null;
  readonly name: string;
  readonly classes: string[];
  readonly nodes: Child[];
  readonly attributes: Record<string, string>;

  constructor(name: string, classes: string[], nodes: Child[], attributes: Record<string, string> = {}) {
    this.attributes = attributes;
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
  get nodeName(): string {
    return this.name.toUpperCase();
  }
  get childNodes(): object[] {
    const { nodes } = this;
    return nodes.map((node, index) =>
      typeof node === "string"
        ? {
            nodeName: "#text",
            hasChildNodes: (): boolean => false,
            get textContent() {
              return nodes[index] as string;
            },
            set textContent(text: string) {
              nodes[index] = text;
            },
          }
        : node,
    );
  }
  get html(): string {
    const inner = this.nodes.map((node) => (typeof node === "string" ? node : node.html)).join("");
    return this.name === "br" ? "<br>" : `<${this.name}>${inner}</${this.name}>`;
  }

  getAttribute(name: string): string | null {
    return this.attributes[name] ?? null;
  }
  matches(selectors: string): boolean {
    return selectors
      .split(", ")
      .some((selector) =>
        selector.startsWith(".")
          ? this.classes.includes(selector.slice(1))
          : selector === `[data-slot="${this.attributes["data-slot"]}"]` || this.name === selector,
      );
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

  hasChildNodes(): boolean {
    return this.nodes.length > 0;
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
      this.attributes,
    );
  }
}

function fake(node: DefaultTreeAdapterMap["childNode"]): Child {
  if ("value" in node) return node.value;
  if (!("tagName" in node)) return "";
  const classes = node.attrs.find(({ name }) => name === "class")?.value.split(" ") ?? [];
  const attributes = Object.fromEntries(node.attrs.map(({ name, value }) => [name, value]));
  return new FakeElement(node.tagName, classes, node.childNodes.map(fake), attributes);
}

const math = createMathPlugin({ singleDollarTextMath: true });

const FORMATS = {
  CSV: (row: string[]) => streamdown.tableDataToCSV({ headers: [], rows: [row] }),
  TSV: (row: string[]) => streamdown.tableDataToTSV({ headers: [], rows: [row] }),
  Markdown: (row: string[]) =>
    streamdown.tableDataToMarkdown({ headers: ["Cell"], rows: [row] }).split("\n").at(-1),
};

function copiedTable(format: keyof typeof FORMATS, ...cells: string[]): FakeElement {
  const rows = cells.map((cell) => `| ${cell} |`).join("\n");
  const html = renderToStaticMarkup(
    react.createElement(CitationsProvider, {
      value: citations,
      children: react.createElement(streamdown.Streamdown, {
        mode: "static",
        plugins: { math },
        rehypePlugins: [...Object.values(streamdown.defaultRehypePlugins), [rehypeCitationRefs, { numbers: citations.numbers }]],
        components: { [CITATION_REF_TAG]: CitationRef } as streamdown.StreamdownProps["components"],
        children: `| Cell |\n| --- |\n${rows}`,
      }),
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
  const table = page.querySelector("table")!;
  actions.onClick?.();
  assert.equal(page.textContent, shown, "the page is as it was after the click");
  return table;
}

function pick(format: keyof typeof FORMATS, ...cells: string[]) {
  const table = copiedTable(format, ...cells) as unknown as HTMLElement;
  return streamdown.extractTableDataFromElement(table).rows.map(FORMATS[format]);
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

test("source numbers of an answer from files don't stick to the copied cells", () => {
  const cases = {
    "up to £600 【source:1】.": "up to £600.",
    "£48 【source:1】, £54 【source:2】 a year": "£48, £54 a year",
    "**£950** 【source:1】": "£950",
    "£950 **【source:1】** a month": "£950 a month",
    "$950$ 【source:1】": "950",
    "[lease](https://example.com) 【source:1】": "lease",
    "`x = 1` 【source:2】": "x = 1",
    "paid 【source:1】, 【source:2】": "paid",
    "paid 【source:1】, 【source:2】.": "paid.",
    "paid (【source:1】) (see 【source:2】)": "paid (see)",
    "paid 【source:1】-【source:2】": "paid",
    "£950 【source:1】-£980 【source:2】": "£950-£980",
    "£950 【source:1】per month": "£950 per month",
    "12 <b>【source:1】</b>34": "12 34",
    "annual <em>【source:1】</em>premium": "annual premium",
    "12 (【source:1】)34": "12 34",
    "paid (【source:1】), (【source:2】).": "paid.",
    "payé 【source:1】annuellement": "payé annuellement",
    "١٢ 【source:1】٣٤": "١٢ ٣٤",
    "賃料【source:1】は950円": "賃料は950円",
    "٩٥٠ ريال 【source:1】، نقدا": "٩٥٠ ريال، نقدا",
    "£45 [7]": "£45 [7]",
    "\uFFFC logo 【source:1】": "\uFFFC logo",
    "`argv[1]`": "argv[1]",
    "[1](https://example.com)": "1",
  };
  assert.deepEqual(pick("TSV", ...Object.keys(cases)), Object.values(cases));
});

test("a source number with no text before it stays readable", () => {
  const cases = {
    "【source:1】": "[1]",
    "**【source:2】**": "[2]",
    "[3]": "[3]",
    "【source:1】, 【source:2】": "[1],[2]",
    "【source:1】–【source:2】": "[1]–[2]",
    "【source:1】 and 【source:2】": "[1] and[2]",
    "【source:1】 oder 【source:2】": "[1] oder[2]",
    "【source:1】 versus 【source:2】": "[1] versus[2]",
    "【source:1】 अथवा 【source:2】": "[1] अथवा[2]",
    "【source:1】 и 【source:2】": "[1] и[2]",
    "(【source:1】)": "([1])",
    "(【source:1】), (【source:2】)": "([1]), ([2])",
    "(【source:1】) and (【source:2】)": "([1]) and ([2])",
    "【source:1】 vs. 【source:2】": "[1] vs.[2]",
    "(【source:1】, 【source:2】)": "([1],[2])",
    "【source:1】 Quiet hours 【source:2】.": "[1] Quiet hours.",
  };
  assert.deepEqual(pick("TSV", ...Object.keys(cases)), Object.values(cases));
});

test("source numbers around a line break", () => {
  const times = "11:00 【source:1】<br>15:00 【source:2】";
  const files = "【source:1】 lease.pdf<br>【source:2】 rota.pdf 【source:1】";
  assert.deepEqual(pick("CSV", times, files), ['"11:00\n15:00"', '"[1] lease.pdf\n[2] rota.pdf"']);
  assert.deepEqual(pick("TSV", times, files), ["11:00 15:00", "[1] lease.pdf [2] rota.pdf"]);
  assert.deepEqual(pick("Markdown", times, files), ["| 11:00<br>15:00 |", "| [1] lease.pdf<br>[2] rota.pdf |"]);
});

test("a cell keeps its formatting in the HTML that is copied along", () => {
  const cells = ["~~old~~ *new*", "[lease](https://example.com) `x = 1`", "H<sub>2</sub>O", "9:00<br>10:30", "**£950** a month"];
  const html = (...written: string[]) => copiedTable("CSV", ...written).html.replaceAll("<span></span>", "");
  assert.equal(html(...cells.map((cell) => `${cell} 【source:1】`)), html(...cells));
  assert.equal(html("9:00 【source:1】<br>*10:30* 【source:2】."), html("9:00<br>*10:30*."));
});
