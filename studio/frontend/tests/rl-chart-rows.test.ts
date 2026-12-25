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

test("a long run is drawn on the steps of the loss charts, with its last point", () => {
  const rows = run(20_000);
  const shown = compressRlRows(rows, [1, 20_000]);
  assert.deepEqual(shown, compressSeries(rows, MAX_RENDER_POINTS));
  assert.equal(shown.at(-1), rows.at(-1));
  assert.ok(shown.length <= MAX_RENDER_POINTS + 1);
});

test("every evaluation stays on the chart, in step order", () => {
  const rows = run(5_000, 113);
  const shown = compressRlRows(rows, [1, 5_000]);
  const evaluated = (list: Row[]) => list.filter((row) => "eval_reward" in row);
  assert.deepEqual(evaluated(shown), evaluated(rows));
  assert.deepEqual(shown, [...shown].sort((a, b) => a.step - b.step));
  assert.ok(shown.length < 1_000);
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
