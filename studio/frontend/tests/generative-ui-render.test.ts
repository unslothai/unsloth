// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { Renderer } from "@openuidev/react-lang";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { openUiLibrary } from "../src/features/generative-ui/library.ts";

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

test("does not throw on a malformed complete program", () => {
  assert.doesNotThrow(() => render("root = Stack([title"));
});

test("an unknown component cannot escape the allow-list", () => {
  const html = render(`root = Stack([evil])
evil = Script("alert(1)")`);
  assert.ok(!html.includes("alert(1)"));
  assert.ok(!html.includes("<script"));
});
