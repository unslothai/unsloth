// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Deterministic fixtures for retrieved data: what the renderer accepts, refuses and shows.
// They pin supported behavior; they cannot make a model's numbers true.
import assert from "node:assert/strict";
import test from "node:test";
import { Renderer } from "@openuidev/react-lang";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { checkChartData, openUiLibrary } from "../src/features/generative-ui/library.ts";
import { buildOpenUiInstructions } from "../src/features/generative-ui/prompt.ts";

function render(ui: string): string {
  return renderToStaticMarkup(
    createElement(Renderer, { response: ui, library: openUiLibrary, isStreaming: false } as never),
  );
}

const series = (category: string, values: unknown[]) => ({ props: { category, values } });
const DIAGNOSTIC = /Chart data is incomplete or invalid/;

// January 30, February missing, March 40, April missing, May 35.
const OBSERVED = `labels = ["2026-01", "2026-03", "2026-05"]
observed = [30, 40, 35]`;

test("observed values render as given, with the highest observed value and coverage", () => {
  const html = render(`root = Stack([chart, table, high, note])
${OBSERVED}
chart = BarChart(labels, [Series("Close (USD)", observed)])
table = Table([Col("Date", labels), Col("Close (USD)", observed, "number")])
high = MetricIndicatorInline("$" + @Max(observed), "Highest observed close")
note = Callout("info", "Partial data", "3 of 5 months found (February and April missing)")`);
  assert.doesNotMatch(html, DIAGNOSTIC);
  assert.match(html, /openui-bar-chart/);
  assert.match(html, /\$40/);
  assert.match(html, /3 of 5 months found/);
  // Each date keeps its own value in table order.
  const cells = [...html.matchAll(/<td[^>]*>(.*?)<\/td>/g)].map((m) => m[1].replace(/<[^>]+>/g, ""));
  assert.deepEqual(cells, ["2026-01", "30", "2026-03", "40", "2026-05", "35"]);
});

test("a missing observation is refused, never drawn as zero or a guess", () => {
  for (const values of [[30, null, 40, null, 35], [30, undefined, 40, undefined, 35]]) {
    const result = checkChartData(["Jan", "Feb", "Mar", "Apr", "May"], [series("Close", values)]);
    assert.equal(result.valid, false);
    assert.deepEqual(result.validSeries, []);
  }
  // Labels kept for missing months but values omitted: OpenUI would read the gaps as 0.
  const ragged = checkChartData(["Jan", "Feb", "Mar", "Apr", "May"], [series("Close", [30, 40, 35])]);
  assert.equal(ragged.valid, false);
  const html = render(`root = Stack([LineChart(["Jan", "Feb", "Mar", "Apr", "May"], [Series("Close", [30, 40, 35])])])`);
  assert.match(html, DIAGNOSTIC);
  assert.doesNotMatch(html, /openui-line-chart/);
});

test("missing values across several series keep only the complete series", () => {
  const complete = series("Observed high", [31, 42, 37]);
  const result = checkChartData(
    ["2026-01", "2026-03", "2026-05"],
    [complete, series("Observed low", [28, null, 33])],
  );
  assert.equal(result.valid, false);
  assert.deepEqual(result.validSeries, [complete]);
});

test("empty, duplicate-date and non-finite datasets are refused", () => {
  assert.equal(checkChartData([], [series("Close", [])]).valid, false);
  assert.equal(checkChartData(["2026-01"], []).valid, false);
  assert.equal(checkChartData(["2026-01", "2026-01"], [series("Close", [30, 31])]).valid, false);
  assert.equal(checkChartData([1, "1"], [series("Close", [30, 31])]).valid, false);
  for (const bad of [NaN, Infinity, -Infinity, "40"]) {
    assert.equal(checkChartData(["a", "b"], [series("Close", [30, bad])]).valid, false);
  }
  assert.match(render(`root = Stack([BarChart([], [Series("Close", [])])])`), DIAGNOSTIC);
});

test("unsorted observations are not reordered away from their dates", () => {
  const labels = ["2026-05", "2026-01", "2026-03"];
  const close = series("Close", [35, 30, 40]);
  const result = checkChartData(labels, [close]);
  assert.equal(result.valid, true);
  assert.deepEqual(close.props.values, [35, 30, 40]);
  assert.deepEqual(labels, ["2026-05", "2026-01", "2026-03"]);
});

test("requested interpolation and forecasts stay separate, labelled series", () => {
  const html = render(`root = Stack([observedChart, forecastTable])
observedChart = LineChart(["Jan", "Mar", "May"], [Series("Observed", [30, 40, 35]), Series("Interpolated (requested)", [30, 40, 35])])
forecastTable = Table([Col("Month", ["Jun", "Jul"]), Col("Forecast (not observed)", [36, 37], "number")])`);
  assert.doesNotMatch(html, DIAGNOSTIC);
  assert.match(html, /Forecast \(not observed\)/);
});

test("the prompt rule matches the renderer: no invented, zero-filled or mixed data", () => {
  const prompt = buildOpenUiInstructions();
  assert.match(prompt, /Never invent, estimate, interpolate or zero-fill a missing observation unless asked/);
  assert.match(prompt, /charts cannot show gaps, so omit unobserved labels/);
  assert.match(prompt, /Labels are unique; each Series has one finite number per label/);
  assert.match(prompt, /Keep forecasts and estimates in their own labelled Series or table/);
});
