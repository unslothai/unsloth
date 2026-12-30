// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ToolOutputText } from "../src/components/assistant-ui/tool-output-text.ts";
import { readSrc } from "./helpers/kit.ts";

const plain = (html: string) =>
  html.replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");

function shown(text: string) {
  const html = renderToStaticMarkup(createElement(ToolOutputText, { text }));
  const whole = [...html.matchAll(/<span class="whitespace-pre">([^]*?)<\/span>/g)].map((m) => plain(m[1]));
  assert.equal(plain(html.replace(/<\/?span[^>]*>/g, "")), text, "the text itself never changes");
  return whole;
}

const RAIN = [
  "month      1     2     3     4     5     6     7     8     9      10    11    12",
  "station                                                                        ",
  "Airport  17.9   9.6   3.1  10.4   1.2  22.1  27.4  30.9  20.5   19.5  27.8  28.4",
  "Hilltop  37.2   0.8  39.7  52.0  32.8  38.2  28.2  43.1  32.6  149.1  49.4  44.5",
];
RAIN[1] = RAIN[1].padEnd(RAIN[0].length);
const SENTENCE = "Hilltop had the most rain of all three stations.  It was wettest there in October.  ".repeat(4);

test("a printed table keeps its lines and the text around it wraps", () => {
  const table = RAIN.join("\n");
  assert.deepEqual(shown(`${SENTENCE}\n${table}\n\n[3 rows x 12 columns]\n${SENTENCE}`), [`${table}\n`]);
  assert.deepEqual(shown(table), [table]);
  const windows = RAIN.join("\r\n");
  assert.deepEqual(shown(windows), [windows]);
});

test("every kind of table counts, one with an emoji or a single column too", () => {
  for (const table of [
    ["| station | rain |", "|:--------|-----:|", "| Hilltop | 37.2 |"],
    ["┌─────────┬──────┐", "│ station ┆ rain │", "╞═════════╪══════╡", "│ Hilltop ┆ 37.2 │", "└─────────┴──────┘"],
    ["      note  sun", "0  sunny 🌵    1", "1      dry    2"],
    ["                 title", "0  A long day in Leeds"],
  ])
    assert.equal(shown(table.join("\n")).join(""), table.join("\n"));
});

test("sentences, code, lists and links wrap as before", () => {
  const link = (n: number) => `  "https://example.com/${"a".repeat(90)}/${n}.png",`;
  for (const text of [
    "",
    "\n\n",
    SENTENCE,
    `${SENTENCE}\n${SENTENCE.slice(3)}`,
    `[\n${link(1)}\n${link(2)}\n]`,
    "def f():\n    return 12\n    return 13",
    "drwxr-xr-x  2 ana ana  4096 Dec 28 notes\n-rw-r--r--  1 ana ana 15098 Dec 28 weather.csv",
  ])
    assert.deepEqual(shown(text), [], text);
});

test("one very long line is shown at once", () => {
  const start = performance.now();
  assert.deepEqual(shown(`{${"a".repeat(400_000)}}`), []);
  assert.ok(performance.now() - start < 1000);
});

test("all four output boxes use it", () => {
  for (const file of ["tool-result-output", "tool-live-output", "background-task-panel", "tool-ui-code-execution"])
    assert.match(readSrc(`components/assistant-ui/${file}.tsx`), /<ToolOutputText text=/, file);
});

test("a DataFrame keeps its original index and total shape without guessing from spacing", () => {
  const text = JSON.stringify({
    type: "studio.table.v1",
    shape: [150, 3],
    columns: ["Town", "Rain"],
    dtypes: ["object", "float64"],
    index: "station",
    rows: [["300", "Hilltop", "37.2"]],
  });
  const html = renderToStaticMarkup(createElement(ToolOutputText, { text }));
  assert.match(html, /<caption[^>]*>Showing 1 of 150 rows, 2 of 3 columns<\/caption>/);
  assert.match(html, /<th[^>]*>station<\/th>/);
  assert.match(html, /<th[^>]*>300<\/th><td[^>]*>Hilltop<\/td><td[^>]*>37.2<\/td>/);
  assert.deepEqual(shown(text.slice(0, -1)), []);
});
