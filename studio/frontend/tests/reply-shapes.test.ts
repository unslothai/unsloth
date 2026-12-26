// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { promisify } from "node:util";

import type { Element } from "hast";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Streamdown, defaultRehypePlugins } from "streamdown";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { chartOf, datedListOf, figuresIn, galleryOf } = await import(
  "../src/components/assistant-ui/reply-shapes.ts"
);
const { ReplyShapesContext, useReplyChoice } = await import(
  "../src/components/assistant-ui/reply-shapes-context.ts"
);
const { rehypeAutoDirection } = await import("../src/components/assistant-ui/rehype-auto-direction.ts");

/** The first element of a kind in some Markdown, as the chat's components get it. */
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

/** The chart of a table, with its columns shortened to their names per panel. */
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
});

test("a chart reads each column by its own marks, then the table's, then the app's language", () => {
  const values = (rows: string[][], locale: string) =>
    chart(rows, locale)?.panels.flatMap(({ series }) => series.map((one) => one.values));
  for (const locale of ["en", "de", "fr", "ja", "ar", "pt-BR"]) {
    assert.deepEqual(values(column("v", "5,4", "6,1"), locale), [[5.4, 6.1]], locale);
    const decided = [["", "a", "b"], ["x", "1.234", "0,5"], ["y", "2.345", "0,7"]];
    assert.deepEqual(values(decided, locale), [[1234, 2345], [0.5, 0.7]], locale);
  }
  for (const [locale, one] of [["en", 1.234], ["ja", 1.234], ["de", 1234], ["pt-BR", 1234], ["tr", 1234]] as const) {
    assert.equal(values(column("v", "1.234", "2.345"), locale)?.[0][0], one, locale);
  }
  const people = chart(column("Population", "1,428,627,663", "**1,425,671,352**"));
  assert.deepEqual(people?.panels[0].series[0], {
    name: "Population",
    values: [1_428_627_663, 1_425_671_352],
    texts: ["1,428,627,663", "1,425,671,352"],
  });
  assert.deepEqual(values(column("السكان", "١٠٬٢٠٣٬٦٩٣", "٧٬٠٠٩٬١٠٠"), "ar"), [[10_203_693, 7_009_100]]);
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
  // Not years or ids after all.
  for (const [header, ...cells] of [
    ["Seats", "2024", "350"],
    ["Price", "$2024", "$2025"],
    ["Share", "0.5", "0.25"],
    ["Paid", "17", "42"],
  ]) {
    assert.deepEqual(chart(column(header, ...cells))?.names, [[header]], header);
  }
});

test("a column that counts the rows leaves the labels to the names beside it", () => {
  const ranked = (first: string[], second: string[]) =>
    chart([["#", "Name", "Stars"], ...first.map((cell, at) => [cell, second[at], `${at + 5}`])]);
  assert.deepEqual(ranked(["1", "2", "3"], ["a", "b", "c"])?.labels, ["a", "b", "c"]);
  assert.deepEqual(ranked(["#1", "#2"], ["2024", "2025"])?.labels, ["2024", "2025"]);
  assert.deepEqual(ranked(["1", "3"], ["a", "b"])?.labels, ["1", "3"]);
  const epochs = chart([["Epoch", "Loss"], ["1", "2.4"], ["2", "1.8"]]);
  assert.deepEqual([epochs?.kind, epochs?.labels, epochs?.names], ["line", ["1", "2"], [["Loss"]]]);
});

test("units and sizes far apart get a panel each, with four columns at most", () => {
  const rows = (...cells: string[]) => [["", ..."ABCDEF".slice(0, cells.length)], ["x", ...cells], ["y", ...cells]];
  const mixed = chart(rows("82.1%", "71 tok/s", "91.3%"));
  assert.deepEqual(mixed?.names, [["A", "C"], ["B"]]);
  assert.deepEqual(mixed?.panels.map(({ unit }) => unit), ["%", "tok/s"]);
  assert.deepEqual(chart(rows("10", "100", "101"))?.names, [["A", "B"], ["C"]]);
  assert.deepEqual(chart(rows("0", "5000", "-600"))?.names, [["A", "B", "C"]]);
  assert.deepEqual(chart(rows("1", "2", "3", "4", "5", "6"))?.names, [["A", "B", "C", "D"], ["E", "F"]]);
});

test("the chart library is loaded with the first chart", () => {
  const folder = new URL("../src/components/assistant-ui/", import.meta.url);
  const importing = (what: RegExp) =>
    readdirSync(folder, { recursive: true, encoding: "utf8" })
      .filter((name) => /\.tsx?$/.test(name) && what.test(readFileSync(new URL(name, folder), "utf8")));
  assert.deepEqual(importing(/from "(?:recharts|@\/components\/ui\/chart)"/), ["table-chart.tsx"]);
  assert.deepEqual(importing(/from "[^"]*\/table-chart"/), []);
});

test("a choice is kept for one text of one reply", () => {
  function choice(messageId: string, kind: "written" | "chart", text: string) {
    let result: ReturnType<typeof useReplyChoice> | undefined;
    const Probe = () => {
      result = useReplyChoice(kind, text);
      return null;
    };
    const value = { messageId, shapes: true };
    renderToStaticMarkup(createElement(ReplyShapesContext.Provider, { value }, createElement(Probe)));
    assert.ok(result);
    return result;
  }
  const on = () =>
    [
      ["m1", "written", "a\n1"],
      ["m1", "written", "a\n2"],
      ["m2", "written", "a\n1"],
      ["m1", "chart", "a\n1"],
    ].map(([id, kind, text]) => choice(id, kind as "written", text)[0]);
  assert.deepEqual(on(), [false, false, false, false]);
  choice("m1", "written", "a\n1")[1](true);
  // Drawn again, as after scrolling away and back.
  assert.deepEqual(on(), [true, false, false, false]);
  choice("m1", "written", "a\n1")[1](false);
  assert.deepEqual(on(), [false, false, false, false]);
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

// Vite's Markdown plugins keep close hooks alive, so a child process renders every case and exits.
const rendered: Promise<Record<string, string>> = promisify(execFile)(
  process.execPath,
  ["--experimental-strip-types", "--input-type=module", "--eval", RENDER],
  { env: { ...process.env, ALL, ORDINARY }, maxBuffer: 20_000_000, timeout: 120_000 },
).then(({ stdout }) => JSON.parse(stdout));
// Each test awaits it and reports the failure itself.
rendered.catch(() => undefined);

const shapes = (html: string) => html.match(/aui-(?:md-figures|timeline|gallery)(?=[ "])/g) ?? [];

test("only a finished live reply shows them, and only while the setting is on", async () => {
  const html = await rendered;
  assert.deepEqual(shapes(html.finished), ["aui-md-figures", "aui-timeline", "aui-gallery"]);
  assert.equal(html.finished.match(/aria-label="Show as written"/g)?.length, 3);
  for (const name of ["running", "thinking", "without the mark", "a README", "switched off"]) {
    assert.match(html[name], /Sputnik/, name);
    assert.deepEqual(shapes(html[name]), [], name);
    assert.doesNotMatch(html[name], /Show as written/, name);
  }
});

test("every finished reply offers a chart, and other Markdown doesn't", async () => {
  const html = await rendered;
  const offers = (name: string) => html[name].match(/aria-label="Show chart"/g)?.length ?? 0;
  for (const name of ["finished", "without the mark", "switched off"]) assert.equal(offers(name), 1, name);
  for (const name of ["running", "thinking", "a README"]) assert.equal(offers(name), 0, name);
});

test("Copy takes the original table", async () => {
  const html = await rendered;
  // Streamdown copies the first table in the element with this mark.
  const original = (name: string) => {
    const from = html[name].indexOf('data-streamdown="table-wrapper"');
    return html[name].slice(html[name].indexOf("<table", from), html[name].indexOf("</table>", from));
  };
  assert.match(original("finished"), /<th[^>]*>Revenue<\/th>.*<td[^>]*>\$1\.24M<\/td>/);
  assert.equal(original("finished").replace(' dir="ltr"', ""), original("without the mark"));
});

test("the text of a timeline stays whole, with the marks after its dates", async () => {
  const html = await rendered;
  const words = (name: string) => {
    const list = /<ul[^]*?<\/ul>/.exec(html[name])?.[0] ?? "";
    return list.replace(/<span class="aui-shape-actions">[^]*?<\/button><\/span>/, "").replace(/<[^>]*>/g, "");
  };
  assert.match(words("finished"), /1957: Sputnik/);
  assert.equal(words("finished"), words("without the mark"));
});

test("other lists and paragraphs look as Streamdown draws them", async () => {
  const html = await rendered;
  assert.equal(html.ordinary, html["ordinary, by Streamdown"]);
});
