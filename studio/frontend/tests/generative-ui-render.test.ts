// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { Renderer } from "@openuidev/react-lang";
import { ThemeProvider } from "@openuidev/react-ui";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { openUiLibrary } from "../src/features/generative-ui/library.ts";
import {
  openUiDarkTheme,
  openUiLightTheme,
} from "../src/features/generative-ui/theme.ts";

function render(ui: string, streaming = false): string {
  return renderToStaticMarkup(
    createElement(Renderer, {
      response: ui,
      library: openUiLibrary,
      isStreaming: streaming,
    } as never),
  );
}

test("renders a bar chart, a table and a metric card", () => {
  const html = render(`root = Stack([heading, chart, table, metric])
heading = TextContent("Local models", "large-heavy")
chart = BarChart(labels, [series], "grouped")
labels = ["4-bit", "8-bit", "16-bit"]
series = Series("Memory (GB)", [4.1, 7.8, 15.6])
table = Table([nameCol, speedCol])
nameCol = Col("Model", ["Qwen 4B", "Qwen 14B"])
speedCol = Col("Tokens/s", [42, 18], "number")
metric = Card([metricLabel, metricValue, progress])
metricLabel = TextContent("Context used", "small")
metricValue = MetricIndicatorInline("72%", "of 128K")
progress = Progress("Context", 72, 100, true)`);

  assert.match(html, /Local models/);
  assert.match(html, /openui-bar-chart/);
  assert.match(html, /Qwen 4B/);
  assert.match(html, /72%/);
  assert.match(html, /role="progressbar"/);
  assert.match(html, /aria-valuenow="72"/);
});

test("does not throw on truncated streaming output", () => {
  assert.doesNotThrow(() =>
    render("root = Stack([title]\ntitle = TextCon", true),
  );
});

test("fractional progress displays the same value as the bar", () => {
  const html = render('root = Stack([Progress("Fraction", 0.25, 1, true)])');
  assert.match(html, /aria-valuenow="0.25"/);
  assert.match(html, />0\.25 \/ 1</);
});

test("does not throw on a malformed complete program", () => {
  assert.doesNotThrow(() => render("root = Stack([title"));
});

test("an unknown component cannot escape the allow-list", () => {
  const html = render(`root = Stack([evil])
evil = Script("alert(1)")`);
  assert.ok(!html.includes("alert(1)"));
  assert.ok(!html.includes("<script"));
});

test("text components do not load Markdown images", () => {
  const html = render(`root = Stack([CardHeader("![image](https://example.invalid/header.png)"), TextContent("!" + "[image](https://example.invalid/body.png)"), MarkDownRenderer("![image](https://example.invalid/markdown.png)")])`);
  assert.doesNotMatch(html, /<img\b/);
  assert.doesNotMatch(html, /src="https:/);
});

test("option cards do not load Markdown images from their items", () => {
  const html = render(`root = Stack([cards])
cards = OptionCards("pick", "single", [OptionCard("a", "![x](https://example.invalid/title.png)", "!" + "[y](https://example.invalid/subtitle.png)")])`);
  assert.match(html, /openui-option-card__title/);
  assert.doesNotMatch(html, /<img\b/);
  assert.doesNotMatch(html, /src="https:/);
});

test("a chart warns about incomplete data and preserves a valid sibling series", () => {
  const html = render(`root = Stack([TextContent("Summary"), LineChart(["1", "2"], [Series("Valid", [5, 6]), Series("Missing", [3])])])`);
  assert.match(html, /Summary/);
  assert.match(html, /Chart data is incomplete or invalid/);
  assert.match(html, /Valid/);
  assert.doesNotMatch(html, />Missing</);
});

test("elapsed time chart labels can be numbers", () => {
  const html = render(`root = Stack([LineChart([0, 5, 10], [Series("Projected", [100, 150, 225])], null, "Years", "USD")])`);
  assert.match(html, /openui-line-chart/);
  assert.match(html, /Projected/);
  assert.doesNotMatch(html, /Chart data is incomplete or invalid/);
});

test("a dense discrete slider is stopped before options are allocated", () => {
  const html = render(`root = Stack([TextContent("Summary"), Slider("amount", "discrete", 0, 1000000, 1, [1])])`);
  assert.match(html, /Summary/);
  assert.match(html, /invalid range or too many choices/);
});

test("a bounded fractional discrete slider remains usable", () => {
  const html = render(`root = Stack([Slider("rate", "discrete", 1, 15, 0.125, [6.5], "Mortgage rate")])`);
  assert.match(html, /Mortgage rate/);
  assert.doesNotMatch(html, /invalid range or too many choices/);
});

test("Stack translates explicit wrap flags and defaults to wrapping rows only", () => {
  for (const direction of ["row", "column"]) {
    for (const wrap of [true, false, undefined]) {
      const args = wrap === undefined ? "" : `, "m", "start", "start", ${wrap}`;
      const html = render(`root = Stack([TextContent("Item")], "${direction}"${args})`);
      const expected = (wrap ?? direction === "row") ? "wrap" : "nowrap";
      assert.match(html, new RegExp(`flex-wrap:${expected}`));
    }
  }
});

test("cards made of form controls wrap by default", () => {
  const ui = `root = Stack([Card([FormControl("Miles", Input("miles")), FormControl("Hours", Input("hours"))])])`;
  assert.match(render(ui), /unsloth-openui-card--controls/);
});

test("chart series use distinguishable theme colors in both modes", () => {
  const program = `root = Stack([chart])
chart = BarChart(["4B", "14B", "32B"], [qwen, llama], "grouped")
qwen = Series("Qwen", [42, 18, 9])
llama = Series("Llama", [36, 16, 8])`;

  for (const [mode, theme] of [
    ["light", openUiLightTheme],
    ["dark", openUiDarkTheme],
  ] as const) {
    const html = renderToStaticMarkup(
      createElement(ThemeProvider, {
        mode,
        lightTheme: openUiLightTheme,
        darkTheme: openUiDarkTheme,
        children: createElement(Renderer, {
          response: program,
          library: openUiLibrary,
          isStreaming: false,
        } as never),
      }),
    );
    const colors = new Set(
      [...html.matchAll(/(?:fill|stroke)="(#[0-9a-fA-F]{6})"/g)].map(
        (match) => match[1]!.toLowerCase(),
      ),
    );
    assert.ok(
      colors.size >= 2,
      `${mode} chart rendered ${colors.size} series color(s): ${[...colors].join(", ")}`,
    );
    assert.ok(
      [...colors].some((color) =>
        theme.barChartPalette?.includes(color),
      ),
      `${mode} chart did not use the configured palette`,
    );
  }
});
