// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as timeAxis from "../src/features/monitor/time-axis.ts";
import { type Props, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function openChart(props: () => Props) {
  let seen = true;
  let drawn = 0;
  const memo = (component: (props: Props) => unknown, same: (before: Props, next: Props) => boolean) => {
    let last: { props: Props; out: unknown } | undefined;
    return function Memoized(next: Props) {
      if (last && same(last.props, next)) return last.out;
      drawn += 1;
      last = { props: next, out: component(next) };
      return last.out;
    };
  };
  const { TimeSeriesChart } = loadWithStubs<Record<string, (props: Props) => unknown>>(
    new URL("../src/features/monitor/time-series.tsx", import.meta.url),
    {
      react: { ...react, memo },
      "react/jsx-runtime": jsxRuntime,
      "@/hooks/use-can-be-seen": { useCanBeSeen: () => seen },
      "@/lib/time-format": { withTimeFormat: (options: object) => options },
      "@/lib/utils": { cn: () => "" },
      "./time-axis": timeAxis,
    },
  );
  const page = open(TimeSeriesChart, props);
  return {
    page,
    see: (next: boolean) => (seen = next),
    draws: () => drawn,
    line: () => page.find("path").at(-1)?.props.d as string,
  };
}

const reading = (values: number[]): Props => ({
  ariaLabel: "CPU",
  times: values.map((_, at) => 1_000_000 + at * 1000),
  series: [{ label: "CPU", color: "red", values }],
  windowMs: 60_000,
  max: 100,
  formatValue: String,
});

test("a chart out of sight keeps its drawing and shows the present state once it is back", async () => {
  let props = reading([10, 20]);
  const chart = openChart(() => props);
  await chart.page.settle();
  const before = chart.line();
  props = reading([10, 20, 30]);
  await chart.page.settle();
  const live = chart.line();
  assert.notEqual(live, before);

  chart.see(false);
  const draws = chart.draws();
  for (const next of [[10, 20, 30, 40], [10, 20, 30, 40, 90]]) {
    props = reading(next);
    await chart.page.settle();
  }
  assert.equal(chart.draws(), draws);
  assert.equal(chart.line(), live);

  chart.see(true);
  await chart.page.settle();
  assert.equal(chart.draws(), draws + 1);
  assert.equal(chart.line().split("L").length, 5);
});

test("the pointer over a chart moves the marker without drawing the lines again", async () => {
  const props = reading([10, 20, 30, 40]);
  const chart = openChart(() => props);
  await chart.page.settle();
  const line = chart.page.find("path").at(-1);
  const box = { getBoundingClientRect: () => ({ left: 0, width: 300 }) };
  const labels: string[] = [];
  for (const clientX of [0, 280, 300]) {
    chart.page.find("div", { role: "img" })[0].props.onPointerMove({ clientX, currentTarget: box });
    await chart.page.settle();
    labels.push(chart.page.find("span").at(-1)?.props.children[0]);
  }
  assert.deepEqual(labels, ["10", "30", "40"]);
  assert.equal(chart.page.find("path").at(-1), line);
});

test("a paused or hidden monitor listens to its held readings only", () => {
  const page = readSrc("features/monitor/monitor-page.tsx");
  assert.match(page, /useLiveMonitorStore\(\(state\) => held \?\? state\)/);
  assert.doesNotMatch(page, /useLiveMonitorStore\(\)/);
});
