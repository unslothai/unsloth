// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  AXIS_H,
  GROUP_H,
  HEAD_LIFT,
  STACK_BELOW,
  TOP,
  barColumns,
  barDensity,
  clampWhisker,
  layoutBars,
  niceMax,
  shownTicks,
  ticks,
} from "../src/features/benchmarks/components/chart-math.ts";

const { rowH: ROW } = barDensity(1);

test("a flat chart lays its rows out top to bottom, pending ones last", () => {
  const l = layoutBars([{ labelled: false, rows: 4 }], 2);
  assert.equal(l.rowH, ROW);
  assert.deepEqual(l.headTops, [null]);
  assert.deepEqual(l.rowTops[0], [TOP, TOP + ROW, TOP + 2 * ROW, TOP + 3 * ROW]);
  assert.deepEqual(l.pendingTops, [TOP + 4 * ROW, TOP + 5 * ROW]);
  assert.equal(l.bottom, TOP + 6 * ROW);
  assert.equal(l.plotH, TOP + 6 * ROW + AXIS_H);
});

test("labelled groups each get a heading band above their rows", () => {
  const l = layoutBars(
    [
      { labelled: true, rows: 2 },
      { labelled: true, rows: 1 },
    ],
    0,
  );
  const top = TOP - HEAD_LIFT;
  assert.deepEqual(l.headTops, [top, top + GROUP_H + 2 * ROW]);
  assert.deepEqual(l.rowTops, [
    [top + GROUP_H, top + GROUP_H + ROW],
    [top + 2 * GROUP_H + 2 * ROW],
  ]);
  assert.equal(l.bottom, top + 2 * GROUP_H + 3 * ROW);
});

test("density tightens on the total row count, pending rows included", () => {
  assert.deepEqual(barDensity(9), { rowH: 36, barH: 20, fontSize: 12.5 });
  assert.deepEqual(barDensity(10), { rowH: 31, barH: 18, fontSize: 12.5 });
  assert.deepEqual(barDensity(15), { rowH: 26, barH: 15, fontSize: 12 });
  assert.equal(layoutBars([{ labelled: false, rows: 8 }], 2).rowH, 31);
});

test("a narrow chart puts each name above its bar, inside the row", () => {
  const rows = [{ labelled: false, rows: 3 }];
  assert.equal(layoutBars(rows, 0, STACK_BELOW).stacked, false);
  const l = layoutBars(rows, 0, STACK_BELOW - 1);
  assert.equal(l.stacked, true);
  assert.ok(l.barDy > l.fontSize);
  assert.ok(l.barDy + l.barH <= l.rowH);
});

test("the label and value columns take what their text needs, up to a share of the chart", () => {
  assert.deepEqual(barColumns(1000, 170, 110), { left: 184, right: 130 });
  const tight = barColumns(500, 400, 400);
  assert.ok(500 - tight.left - tight.right >= 100);
});

test("the axis drops every other tick once their labels would touch", () => {
  assert.deepEqual(shownTicks(100, 400), [0, 20, 40, 60, 80, 100]);
  assert.deepEqual(shownTicks(100, 150), [0, 40, 80]);
});

test("a whisker is clamped to the axis and skipped when it has no width", () => {
  assert.deepEqual(clampWhisker(40, 60, 100), [40, 60]);
  assert.deepEqual(clampWhisker(-5, 8, 100), [0, 8]);
  assert.deepEqual(clampWhisker(95, 104, 100), [95, 100]);
  assert.equal(clampWhisker(50, 50, 100), null);
  assert.equal(clampWhisker(null, 50, 100), null);
  assert.equal(clampWhisker(50, undefined, 100), null);
  assert.equal(clampWhisker(120, 130, 100), null);
});

test("the axis rounds up past the data and ticks it in fifths", () => {
  assert.equal(niceMax(131.3), 150);
  assert.equal(niceMax(0), 1);
  assert.deepEqual(ticks(100), [0, 20, 40, 60, 80, 100]);
});
