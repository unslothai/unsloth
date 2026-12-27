// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import test from "node:test";
import { promisify } from "node:util";

import type { Element } from "hast";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Streamdown, defaultRehypePlugins } from "streamdown";

import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const { chartOf, datedListOf, figuresIn, galleryOf } = await import(
  "../src/components/assistant-ui/reply-shapes.ts"
);
const { rehypeAutoDirection } = await import("../src/components/assistant-ui/rehype-auto-direction.ts");

function nodeOf(tag: "ol" | "p" | "table" | "ul", markdown: string): Element {
  let found: Element | undefined;
  const seen = ({ node }: { node?: Element }) => {
    found ??= node;
    return null;
  };
  const rehypePlugins = [...Object.values(defaultRehypePlugins), rehypeAutoDirection];
  renderToStaticMarkup(
    createElement(Streamdown, { mode: "static", components: { [tag]: seen }, rehypePlugins }, markdown),
  );
  assert.ok(found, markdown);
  return found;
}

const row = (cells: string[]) => `| ${cells.join(" | ")} |`;
const table = (...rows: string[][]) => [rows[0], rows[0].map(() => "---"), ...rows.slice(1)].map(row).join("\n");

test("a table with one short row that holds a number is a group of figures", () => {
  const figures = (...rows: string[][]) => figuresIn(nodeOf("table", table(...rows)));
  assert.equal(figures(["Revenue", "New customers"], ["$1.24M", "3,482"]), 2);
  assert.equal(figures(["Model", "Speed", "Licence"], ["Qwen", "**71** tok/s", "`MIT`"]), 3);
  assert.equal(figures(["الإيرادات", "التسرب"], ["١٬٢٤٠", "٢٫١٪"]), 2);
  assert.equal(figures(["a", "b", "c", "d", "e", "f"], ["1", "2", "3", "4", "5", "6"]), 6);
  assert.equal(figures(["x".repeat(40), "b"], ["x".repeat(24), "2"]), 2);

  const near: Record<string, string[][]> = {
    "two rows": [["a", "b"], ["1", "2"], ["3", "4"]],
    "no row": [["1", "2"]],
    "one column": [["a"], ["1"]],
    "seven columns": [[..."abcdefg"], [..."1234567"]],
    "no number": [["Model", "Licence"], ["Qwen", "MIT"]],
    "a long cell": [["a", "b"], ["x".repeat(25), "2"]],
    "a long header": [["x".repeat(41), "b"], ["1", "2"]],
    "a link": [["a", "b"], ["[1](https://example.com)", "2"]],
    "an empty cell": [["a", "b"], ["1", ""]],
    "a missing label": [["a", ""], ["1", "2"]],
    "an image": [["a", "b"], ["1", "![2](https://example.com/2.png)"]],
  };
  for (const [name, rows] of Object.entries(near)) assert.equal(figures(...rows), 0, name);
  const merged = "<table><tr><th>a</th><th>b</th></tr><tr><td colspan=\"2\">1</td></tr></table>";
  assert.equal(figuresIn(nodeOf("table", merged)), 0);
});

test("a list of three or more items that begin with a bold date is a timeline", () => {
  const timeline = (markdown: string) => datedListOf(nodeOf(/^\d/.test(markdown) ? "ol" : "ul", markdown));
  const dated: Record<string, string> = {
    "a tight list": "- **1957**: Sputnik\n- **April 12, 1961** – Gagarin\n- **1965:** Leonov",
    "a list with paragraphs": "- **1957**\n\n  Sputnik\n\n- **1961** Gagarin\n\n- **1965**\n\n  - Leonov",
    "a numbered list": "1. **09:00** Doors\n2. **09:30 – 10:15** Talk\n3. **12:00** Lunch",
    "dates and nothing else": "- **2023**\n- **2024**\n- **2025**",
    Arabic: "- **١٩٥٧**: سبوتنيك\n- **١٩٦١**: غاغارين\n- **١٩٦٥**: ليونوف",
  };
  for (const [name, markdown] of Object.entries(dated)) {
    assert.deepEqual([timeline(markdown)?.items.length, timeline(markdown)?.long], [3, false], name);
  }
  const long = "- **Monday, September 30, 2024** a\n- **2025** b\n- **2026** c";
  assert.equal(timeline(long)?.long, true);

  const near: Record<string, string> = {
    "two items": "- **1957** Sputnik\n- **1961** Gagarin",
    "an item without a date": "- **1957** Sputnik\n- **1961** Gagarin\n- **Later** Leonov",
    "an item without bold text": "- **1957** Sputnik\n- **1961** Gagarin\n- 1965 Leonov",
    "a date after other words": "- In **1957** a\n- In **1961** b\n- In **1965** c",
    "weekdays alone": "- **Monday** a\n- **Tuesday** b\n- **Wednesday** c",
    "a task list": "- [ ] **1957** a\n- [ ] **1961** b\n- [ ] **1965** c",
  };
  for (const [name, markdown] of Object.entries(near)) assert.equal(timeline(markdown), null, name);
});

const FOLDER = "/api/inference/sandbox/chat-1";

test("a paragraph of stored images and nothing else is a gallery", () => {
  const sources = (markdown: string) => galleryOf(nodeOf("p", markdown))?.map(({ src }) => src) ?? null;
  const stored = [
    `${FOLDER}/one.png`,
    `${FOLDER}/charts/two.webp`,
    "/api/images/gallery/a1/file",
    "/api/images/gallery/a1/file-signed?token=x",
    "/api/video/gallery/v1/frame",
  ];
  assert.deepEqual(sources(stored.map((src) => `![x](${src})`).join("\n")), stored);
  assert.deepEqual(sources(`![x](${stored[0]}) ![x](${stored[1]})`), stored.slice(0, 2));

  const [one, two] = stored.map((src) => `![x](${src})`);
  const near: Record<string, string> = {
    "an image from the web": `${one} ![x](https://example.com/two.png)`,
    "another image of the server": `${one} ![x](/api/hub/logo.png)`,
    "text beside them": `Here: ${one} ${two}`,
    "a linked image": `${one} [${two}](https://example.com)`,
    "a file that isn't an image": `${one} ![x](${FOLDER}/two.csv)`,
  };
  for (const [name, markdown] of Object.entries(near)) assert.equal(sources(markdown), null, name);
});

function chart(rows: string[][] | string, locale = "en") {
  const found = chartOf(nodeOf("table", typeof rows === "string" ? rows : table(...rows)), locale);
  if (!found) return null;
  const { kind, labels, panels, positions } = found;
  return { kind, labels, positions, panels, names: panels.map(({ series }) => series.map(({ name }) => name)) };
}
const column = (header: string, ...cells: string[]) => [["", header], ...cells.map((cell, at) => [`${"abcdefghi"[at]}`, cell])];

test("a chart is a line over dates or an ordered range, otherwise bars", () => {
  const kind = (...labels: string[]) => chart([["x", "y"], ...labels.map((label, at) => [label, `${at}.5`])])?.kind;
  assert.equal(kind("2021", "2022", "2023"), "line");
  assert.equal(kind("2023", "2022", "2021"), "line");
  assert.equal(kind("January", "February", "March"), "line");
  assert.equal(kind("Q1 2025", "Q2 2025"), "line");
  assert.equal(kind("0.1", "0.2", "0.4", "0.8"), "line");
  assert.equal(kind("8 GB", "16 GB", "32 GB"), "line");
  assert.equal(kind("Qwen", "Llama"), "bars");
  assert.equal(kind("8 GB", "32 GB", "16 GB"), "bars");
  assert.equal(kind("2021", "2021", "2022"), "bars");
  assert.equal(kind("2021", "2022", "Total"), "bars");

  const years = chart([["Year", "Sales"], ["2024", "5"], ["2020", "4"], ["2010", "3"]]);
  assert.deepEqual(years?.labels, ["2024", "2020", "2010"]);
  assert.deepEqual(years?.positions, [2024, 2020, 2010]);
  assert.deepEqual(chart([["Month", "Sales"], ["May", "5"], ["June", "4"]])?.positions, [0, 1]);
  const latestFirst = chart([["Month", "Sales"], ["June 2026", "5"], ["May 2026", "4"], ["December 2025", "3"]]);
  assert.deepEqual(latestFirst?.positions, [2, 1, 0]);
  assert.deepEqual(chart([["Model", "Sales"], ["Qwen", "5"], ["Llama", "4"]])?.positions, [0, 1]);

  const positions = (...labels: string[]) => chart([["x", "y"], ...labels.map((label) => [label, "5"])])?.positions;
  assert.deepEqual(positions("11.2024", "12.2024", "01.2025"), [0, 1, 2]);
  assert.deepEqual(positions("01.2025", "12.2024", "11.2024"), [2, 1, 0]);
  assert.deepEqual(positions("11.24", "12.24", "01.25"), [0, 1, 2]);
  assert.deepEqual(positions("3000 BCE", "2000 BCE", "500 BCE"), [0, 1, 2]);
  assert.deepEqual(positions("1500", "1650", "1990"), [1500, 1650, 1990]);
  assert.deepEqual(positions("1990s", "2000s", "2020s"), [1990, 2000, 2020]);
  assert.deepEqual(positions("1.5", "2", "10"), [1.5, 2, 10]);
  assert.deepEqual(positions("10.25", "12.50", "20.00"), [10.25, 12.5, 20]);
  const german = chart([["Monat", "Umsatz"], ["11.2024", "1.250"], ["12.2024", "1.430"]], "de");
  assert.deepEqual(german?.panels[0].series[0].values, [1250, 1430]);
});

test("a table without a column of numbers in one unit has no chart", () => {
  const none: Record<string, string[][] | string> = {
    "two units": column("Size", "850 MB", "1.2 GB"),
    "a cell without a number": column("Speed", "71", "n/a"),
    "a cell with two numbers": column("Score", "2–1", "3–0"),
    "one row": column("Speed", "71"),
    "no numbers": column("Licence", "MIT", "Apache"),
    "numbers in the first column alone": [["Rank", "Name"], ["10", "a"], ["20", "b"]],
    years: column("Released", "2024", "2025"),
    "Persian years": column("سال", "۱۴۰۲", "۱۴۰۳"),
    "leading zeros": column("Code", "0012", "0340"),
    "long numbers without grouping": column("Account", "1428627663", "1425671352"),
    "merged cells": "<table><tr><th>a</th><th>b</th></tr><tr><td colspan=\"2\">1</td></tr><tr><td>2</td><td>3</td></tr></table>",
    "no header row": "<table><tr><td>a</td><td>1</td></tr><tr><td>b</td><td>2</td></tr></table>",
  };
  for (const header of ["ID", "User ID", "user_id", "userId", "#", "Issue #", "No.", "Nr.", "№", "编号"]) {
    none[header] = column(header, "17", "42");
  }
  for (const [name, rows] of Object.entries(none)) assert.equal(chart(rows, name === "Persian years" ? "fa" : "en"), null, name);
  for (const [header, ...cells] of [
    ["Seats", "2024", "350"],
    ["Price", "$2024", "$2025"],
    ["Share", "0.5", "0.25"],
    ["Paid", "17", "42"],
  ]) {
    assert.deepEqual(chart(column(header, ...cells))?.names, [[header]], header);
  }
});

const FIGURES = table(["Revenue", "Customers"], ["$1.24M", "3,482"]);
const TIMELINE = "- **1957**: Sputnik\n- **April 12, 1961** – Gagarin\n- **1965:** Leonov";
const GALLERY = `![One](${FOLDER}/one.png)\n![Two](${FOLDER}/two.png)`;
const NUMBERS = table(["Model", "Score"], ["Qwen", "82%"], ["Llama", "79%"]);
const ALL = [FIGURES, TIMELINE, GALLERY, NUMBERS].join("\n\n");
const ORDINARY = [
  "One line\nand another with **bold** and `code`.",
  "- a\n- b\n  1. c\n  2. d\n\n     more\n\n- [x] done",
  "3. three\n4. four",
  "> A quote\n>\n> - with a list",
  "![x](https://example.com/x.png)",
  "- ![x](https://example.com/x.png)\n\n  ```js\n  let a = 1;\n  ```",
].join("\n\n");

const RENDER = String.raw`
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  AssistantRuntimeProvider,
  MessagePrimitive,
  ThreadPrimitive,
  useExternalStoreRuntime,
} from "@assistant-ui/react";
import { Streamdown } from "streamdown";
import { createSsrServer } from "./tests/helpers/vite-ssr.ts";

const vite = await createSsrServer();
const { MarkdownText } = await vite.ssrLoadModule("/src/components/assistant-ui/markdown-text.tsx");
const { Reasoning } = await vite.ssrLoadModule("/src/components/assistant-ui/reasoning.tsx");
const { LiveReplyProvider } = await vite.ssrLoadModule("/src/features/chat/live/live-reply.tsx");
const { MarkdownPreview } = await vite.ssrLoadModule("/src/components/markdown/markdown-preview.tsx");
const { useChatPreferencesStore } = await vite.ssrLoadModule("/src/features/chat/stores/chat-preferences-store.ts");
const blocks = await vite.ssrLoadModule("/src/components/assistant-ui/reply-shape-blocks.tsx");
const { ALL, ORDINARY } = process.env;

const ReplyText = () => createElement(LiveReplyProvider, null, createElement(MarkdownText));
const Assistant = () =>
  createElement(MessagePrimitive.Parts, { components: { Text: ReplyText, Reasoning } });
function Harness({ type = "text", mark = "drawings", status = { type: "complete", reason: "stop" } }) {
  const custom = mark ? { liveReplies: mark } : {};
  const message = { id: "m1", role: "assistant", content: [{ type, text: ALL }], status, metadata: { custom } };
  const runtime = useExternalStoreRuntime({
    messages: [message],
    convertMessage: (m) => m,
    isRunning: status.type === "running",
    onNew: async () => {},
  });
  const thread = createElement(ThreadPrimitive.Messages, { components: { AssistantMessage: Assistant } });
  return createElement(AssistantRuntimeProvider, { runtime }, thread);
}
const html = {};
const render = (name, element) => { html[name] = renderToStaticMarkup(element); };
render("finished", createElement(Harness));
render("running", createElement(Harness, { status: { type: "running" } }));
render("thinking", createElement(Harness, { type: "reasoning" }));
render("without the mark", createElement(Harness, { mark: null }));
render("a README", createElement(MarkdownPreview, { markdown: ALL }));
// A static render reads the initial state.
useChatPreferencesStore.getInitialState().showReplyShapes = false;
render("switched off", createElement(Harness));

const components = {
  li: blocks.ReplyListItem,
  ol: blocks.ReplyOrderedList,
  p: blocks.ReplyParagraph,
  ul: blocks.ReplyUnorderedList,
};
render("ordinary", createElement(Streamdown, { mode: "static", components }, ORDINARY));
render("ordinary, by Streamdown", createElement(Streamdown, { mode: "static" }, ORDINARY));
process.stdout.write(JSON.stringify(html), () => process.exit(0));
`;

const rendered: Promise<Record<string, string>> = promisify(execFile)(
  process.execPath,
  ["--experimental-strip-types", "--input-type=module", "--eval", RENDER],
  { env: { ...process.env, ALL, ORDINARY }, maxBuffer: 20_000_000, timeout: 120_000 },
).then(({ stdout }) => JSON.parse(stdout));
rendered.catch(() => undefined);

test("the edge with hidden columns fades, also where a table begins at the right", () => {
  const fades = (direction: "ltr" | "rtl", scrollLeft: number) => {
    const scroller = {
      scrollWidth: 500,
      clientWidth: 300,
      scrollLeft,
      style: { setProperty: () => undefined },
      on: new Set<string>(),
      toggleAttribute: (name: string, on: boolean) => on && scroller.on.add(name),
      addEventListener: () => undefined,
    };
    Object.assign(globalThis, {
      getComputedStyle: () => ({ direction }),
      ResizeObserver: class {
        observe() {}
      },
    });
    loadWithStubs<{ SidewaysScroll: (props: object) => unknown }>(
      new URL("../src/components/assistant-ui/markdown-table.tsx", import.meta.url),
      {
        "react/jsx-runtime": { jsx: () => null },
        react: { useRef: () => ({ current: scroller }), useLayoutEffect: (run: () => void) => run() },
        "react-dom": {},
        streamdown: {},
        "@/components/ui/dialog": {},
        "@/i18n": {},
        "@/lib/toast": {},
        "@/lib/utils": {},
        "@/lib/copy-icon": {},
        "@/lib/expand-icons": {},
        "@hugeicons/core-free-icons": {},
        "@hugeicons/react": {},
        "./rehype-auto-direction": {},
        "./reply-shape-blocks": {},
        "./reply-shapes": {},
        "./reply-shapes-context": {},
      },
    ).SidewaysScroll({});
    return [...scroller.on].map((name) => (name === "data-fade-start" ? "left" : "right"));
  };
  assert.deepEqual([0, 100, 200].map((at) => fades("ltr", at)), [["right"], ["left", "right"], ["left"]]);
  assert.deepEqual([0, -100, -200].map((at) => fades("rtl", at)), [["left"], ["left", "right"], ["right"]]);
});
