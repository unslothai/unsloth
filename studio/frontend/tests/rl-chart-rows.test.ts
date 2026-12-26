// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_RENDER_POINTS,
  buildYDomain,
  compressRlRows,
  compressSeries,
} from "../src/features/studio/sections/charts/utils.ts";
import { readText } from "./helpers/kit.ts";

type Row = Record<string, number>;

function run(steps: number, evalEvery = 0): Row[] {
  return Array.from({ length: steps }, (_, index) => {
    const step = index + 1;
    const row: Row = { step, reward: Math.sin(step) };
    if (evalEvery && step % evalEvery === 0) row.eval_reward = step;
    return row;
  });
}

test("the axis of a very long run is computed instead of overflowing the stack", () => {
  const values = Array.from({ length: 400_000 }, (_, index) => index);
  const [low, high] = buildYDomain(values);
  assert.ok(low < 0 && high > 399_999);
});

test("a short run is drawn as it is", () => {
  const rows = run(MAX_RENDER_POINTS);
  assert.equal(compressRlRows(rows, [1, MAX_RENDER_POINTS]), rows);
});

test("a long run keeps the steps of the loss charts, its last point and few others", () => {
  const rows = run(20_000);
  const shown = new Set(compressRlRows(rows, [1, 20_000]));
  for (const row of compressSeries(rows, MAX_RENDER_POINTS)) assert.ok(shown.has(row));
  assert.ok(shown.has(rows[19_999]));
  assert.ok(shown.size <= 1.5 * MAX_RENDER_POINTS + 2);
});

test("the lowest and highest value of every stretch of each line stay", () => {
  const rows = run(20_000).map((row): Row => ({ ...row, r_format: Math.cos(row.step * 1.7) }));
  rows[7_003].reward = 9;
  rows[12_346].r_format = -9;
  for (const [from, to, stretch] of [[1, 20_000, 100], [5_001, 15_000, 10_000]]) {
    const shown = compressRlRows(rows, [from, to]);
    for (const key of ["reward", "r_format"] as const) {
      for (let start = from; start <= to; start += stretch) {
        const values = (list: Row[]) =>
          list.filter((row) => row.step >= start && row.step < start + stretch).map((row) => row[key]);
        const all = values(rows);
        const drawn = values(shown);
        assert.equal(Math.max(...drawn), Math.max(...all));
        assert.equal(Math.min(...drawn), Math.min(...all));
      }
    }
  }
});

test("a rare line still enters a zoomed window from its last point before it", () => {
  const rows = run(20_000, 500);
  const steps = compressRlRows(rows, [10_100, 10_900])
    .filter((row) => "eval_reward" in row)
    .map((row) => row.step);
  for (const step of [10_000, 10_500, 11_000]) assert.ok(steps.includes(step));
});

test("every evaluation stays on the chart, in step order", () => {
  const rows = run(5_000, 113);
  const shown = compressRlRows(rows, [1, 5_000]);
  const evaluated = (list: Row[]) => list.filter((row) => "eval_reward" in row);
  assert.deepEqual(evaluated(shown), evaluated(rows));
  assert.deepEqual(shown, [...shown].sort((a, b) => a.step - b.step));
  assert.ok(shown.length <= 1.5 * MAX_RENDER_POINTS + 46);
});

test("zooming in shows every step of the window, beside the steps of the loss charts", () => {
  const rows = run(20_000);
  const shown = compressRlRows(rows, [19_601, 20_000]);
  assert.deepEqual(shown.filter((row) => row.step >= 19_601), rows.slice(-400));
  const steps = new Set(shown.map((row) => row.step));
  for (const row of compressSeries(rows, MAX_RENDER_POINTS)) assert.ok(steps.has(row.step));
  assert.ok(shown.length < 2 * MAX_RENDER_POINTS);
});

test("the RL chart draws the reduced rows", () => {
  const card = readText("../src/features/studio/sections/charts/rl-metrics-chart-card.tsx");
  assert.match(card, /compressRlRows\(data, visibleStepDomain\)/);
  assert.match(card, /data=\{shownRows\}/);
});
