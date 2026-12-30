// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { Element } from "hast";
import { createMathPlugin } from "@streamdown/math";
import * as React from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import { Streamdown, defaultRehypePlugins } from "streamdown";

import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const shapes = await import("../src/components/assistant-ui/reply-shapes.ts");
const { chartOf, datedListOf, figuresIn, galleryOf } = shapes;
const { rehypeAutoDirection } = await import("../src/components/assistant-ui/rehype-auto-direction.ts");

function nodeOf(tag: "ol" | "p" | "table" | "ul", markdown: string): Element {
  let found: Element | undefined;
  const seen = ({ node }: { node?: Element }) => {
    found ??= node;
    return null;
  };
  const rehypePlugins = [...Object.values(defaultRehypePlugins), rehypeAutoDirection];
  renderToStaticMarkup(
    React.createElement(Streamdown, {
      mode: "static", components: { [tag]: seen }, rehypePlugins,
      plugins: { math: createMathPlugin({ singleDollarTextMath: true }) },
    }, markdown),
  );
  assert.ok(found, markdown);
  return found;
}

const row = (cells: string[]) => `| ${cells.join(" | ")} |`;
const table = (...rows: string[][]) => [rows[0], rows[0].map(() => "---"), ...rows.slice(1)].map(row).join("\n");

test("a table with one short row that holds a number is a group of figures", () => {
  const figures = (...rows: string[][]) => figuresIn(nodeOf("table", table(...rows)));
  assert.equal(figures(["Revenue", "New customers"], ["$1.24M", "3,482"]), 2);
  assert.equal(figures(["الإيرادات", "التسرب"], ["١٬٢٤٠", "٢٫١٪"]), 2);
  const near: Record<string, string[][]> = {
    "two rows": [["a", "b"], ["1", "2"], ["3", "4"]],
    "one column": [["a"], ["1"]],
    "seven columns": [[..."abcdefg"], [..."1234567"]],
    "no number": [["Model", "Licence"], ["Qwen", "MIT"]],
    "a long cell": [["a", "b"], ["x".repeat(25), "2"]],
    "a link": [["a", "b"], ["[1](https://example.com)", "2"]],
    "an empty cell": [["a", "b"], ["1", ""]],
  };
  for (const [name, rows] of Object.entries(near)) assert.equal(figures(...rows), 0, name);
});

test("timeline separators never hide losses", () => {
  const { ReplyListItem } = loadWithStubs<typeof import("../src/components/assistant-ui/reply-shape-blocks.tsx")>(
    new URL("../src/components/assistant-ui/reply-shape-blocks.tsx", import.meta.url), {
      react: React, "react/jsx-runtime": jsxRuntime, "@/lib/utils": { cn: () => "" },
      "@/i18n": {}, "@hugeicons/core-free-icons": {}, "@hugeicons/react": {},
      "./reply-shapes": shapes,
      "./reply-shapes-context": { ReplyShapesContext: React.createContext({ timeline: { items: ["1:1", "2:1", "3:1"] } }) },
    },
  );
  const html = renderToStaticMarkup(React.createElement(Streamdown, {
    mode: "static", components: { li: ReplyListItem },
  }, "- **2022:** -12%\n- **2023** -.5%\n- **2024** - loss"));
  const visible = html.replace(/<span class="aui-timeline-separator">.*?<\/span>/g, "").replace(/<[^>]+>/g, "");
  assert.match(visible, /2022\s*-12%\s*2023\s*-\.5%\s*2024\s*loss/);
});

test("a list of three or more items that begin with a bold date is a timeline", () => {
  const timeline = (markdown: string) => datedListOf(nodeOf("ul", markdown));
  for (const markdown of [
    "- **1957**: Sputnik\n- **April 12, 1961** – Gagarin\n- **1965:** Leonov",
    "- **1957**\n\n  Sputnik\n\n- **1961** Gagarin\n\n- **1965**\n\n  - Leonov",
  ]) {
    assert.deepEqual([timeline(markdown)?.items.length, timeline(markdown)?.long], [3, false], markdown);
  }
  for (const markdown of [
    "- **1957** Sputnik\n- **1961** Gagarin",
    "- **1957** Sputnik\n- **1961** Gagarin\n- **Later** Leonov",
    "- **1957** Sputnik\n- **1961** Gagarin\n- 1965 Leonov",
    "- [ ] **1957** a\n- [ ] **1961** b\n- [ ] **1965** c",
  ]) {
    assert.equal(timeline(markdown), null, markdown);
  }
});

test("a paragraph of stored images and nothing else is a gallery", () => {
  const sources = (markdown: string) => galleryOf(nodeOf("p", markdown))?.map(({ src }) => src) ?? null;
  const stored = ["/api/inference/sandbox/chat-1/one.png", "/api/images/gallery/a1/file"];
  const [one, two] = stored.map((src) => `![x](${src})`);
  assert.deepEqual(sources(`${one}\n${two}`), stored);
  for (const markdown of [`${one} ![x](https://example.com/two.png)`, `Here: ${one} ${two}`, `${one} [${two}](https://example.com)`]) {
    assert.equal(sources(markdown), null, markdown);
  }
});

const chart = (rows: string[][], locale = "en") => chartOf(nodeOf("table", table(...rows)), locale);
const column = (header: string, ...cells: string[]) => [["", header], ...cells.map((cell, at) => ["abcdefghi"[at], cell])];

test("a large measurement is not an account number", () => {
  for (const values of [[335000000, 40000000], [1400000000, 1300000000]]) {
    assert.deepEqual(chart(column("Population", ...values.map(String)))?.panels[0].series[0].values, values);
  }
  for (const [a, b] of [["$120000000.00", "$90000000.00"], ["120000000 kg", "90000000 kg"], ["120000000.0", "90000000.0"]]) {
    assert.deepEqual(chart(column("Sales", a, b))?.panels[0].series[0].values, [120000000, 90000000], a);
  }
  assert.equal(chart(column("Account", "123456789", "987654321")), null);
});

test("four-digit measurements stay on the value axis", () => {
  const daily = chart([
    ["Day", "Energy (kcal)", "Protein (g)"],
    ["1", "2050", "90"], ["2", "1950", "95"], ["3", "2000", "100"],
  ]);
  assert.deepEqual(daily?.labels, ["1", "2", "3"]);
  assert.deepEqual(daily?.panels.flatMap(({ series }) => series.map(({ values }) => values)),
    [[2050, 1950, 2000], [90, 95, 100]]);
  assert.deepEqual(chart(column("Visitors", "1900", "2000"))?.panels[0].series[0].values, [1900, 2000]);
  assert.equal(chart(column("Year", "2024", "2025")), null);
  assert.equal(chart(column("Jahr", "2024", "2025"), "de"), null);
  assert.equal(chart([["User ID", "Sales"], ["2024", "10"], ["2025", "15"]])?.kind, "bars");
});

test("a chart is a line over dates or an ordered range, otherwise bars", () => {
  const over = (...labels: string[]) => {
    const found = chart([["x", "y"], ...labels.map((label) => [label, "5"])]);
    return [found?.kind, found?.positions];
  };
  assert.deepEqual(over("2024", "2020", "2010"), ["line", [2024, 2020, 2010]]);
  assert.deepEqual(over("June 2026", "May 2026", "December 2025"), ["line", [2, 1, 0]]);
  assert.deepEqual(over("2026-01-01", "2026-03-01", "2026-02-01"), ["line", [0, 2, 1]]);
  assert.deepEqual(over("May 2026", "December 2025", "June 2026"), ["line", [1, 0, 2]]);
  assert.deepEqual(over("2000 BCE", "500 BCE", "3000 BCE"), ["line", [1, 2, 0]]);
  assert.deepEqual(over("AD 99", "AD 100", "AD 12"), ["line", [1, 2, 0]]);
  assert.equal(over("01/03/2026", "03/01/2026", "02/02/2026")[0], "bars");
  assert.deepEqual(over("12/31/99", "01/01/00", "01/02/00"), ["bars", [0, 1, 2]]);
  assert.deepEqual(over("12/31/1999", "01/01/2000", "01/02/2000"), ["line", [0, 1, 2]]);
  assert.deepEqual(over("8 GB", "16 GB", "32 GB")[0], "line");
  assert.deepEqual(over("3000 BCE", "2000 BCE", "500 BCE"), ["line", [0, 1, 2]]);
  for (const labels of [["Qwen", "Llama"], ["8 GB", "32 GB", "16 GB"], ["2021", "2022", "Total"]]) {
    assert.equal(over(...labels)[0], "bars", labels.join());
  }
  const german = chart([["Monat", "Umsatz"], ["11.2024", "1.250"], ["12.2024", "1.430"]], "de");
  assert.deepEqual(german?.panels[0].series[0].values, [1250, 1430]);
  const hours = chart([["Zeit", "Besucher"], ["9.55 Uhr", "980"], ["10.05 Uhr", "1.250"], ["10.15 Uhr", "1.430"]], "de");
  assert.deepEqual(hours?.positions, [0, 1, 2]);
  assert.deepEqual(hours?.panels[0].series[0].values, [980, 1250, 1430]);
  assert.deepEqual(over("9.55", "10.05", "10.15"), ["line", [9.55, 10.05, 10.15]]);
});

test("a table without a column of numbers in one unit has no chart", () => {
  const grouped = chart(column("Price", "100 120", "200 150"));
  assert.deepEqual(grouped?.panels[0].series[0].values, [100120, 200150]);
  for (const rows of [
    column("Price", "~~100~~ 120", "~~200~~ 150"),
    column("Price", "100<br>120", "200<br>150"),
    column("Amount", "2 $\\times 10^3$", "5 $\\times 10^2$"),
    column("Size", "850 MB", "1.2 GB"),
    column("Speed", "71", "n/a"),
    column("Score", "2–1", "3–0"),
    column("Speed", "71"),
    column("Released", "2024", "2025"),
    column("Code", "0012", "0340"),
    column("User ID", "17", "42"),
    column("Due", "5 Mar", "12 Mar"),
    column("発売", "3月", "12月"),
    column("출시", "3월", "12월"),
    [["Rank", "Name"], ["10", "a"], ["20", "b"]],
  ]) {
    assert.equal(chart(rows), null, rows.join(" "));
  }
  assert.ok(chart(column("Seats", "2024", "350")));
  assert.ok(chart(column("Paid", "17", "42")));
  assert.ok(chart(column("Sold", "5 M", "12 M")));
  assert.ok(chart(column("期間", "5日", "12日")));
});
