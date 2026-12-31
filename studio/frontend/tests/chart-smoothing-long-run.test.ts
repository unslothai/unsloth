// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_RENDER_POINTS,
  compressSeries,
  compressedEma,
  ema,
} from "../src/features/studio/sections/charts/utils.ts";
import type { LossHistoryItem } from "../src/features/studio/sections/charts/types.ts";

/** The smoothing as it was: a new object for every step. */
function everyPoint(data: LossHistoryItem[], alpha: number) {
  const isConstant = data.every((point) => point.loss === data[0].loss);
  let last = 0;
  let count = 0;
  return data.map((point) => {
    const next = point.loss;
    if (!Number.isFinite(next) || isConstant) return { ...point, smoothed: next };
    last = last * alpha + (1 - alpha) * next;
    count += 1;
    const debias = alpha === 1 ? 1 : 1 - alpha ** count;
    return { ...point, smoothed: last / debias };
  });
}

const series = (length: number, loss: (i: number) => number) =>
  Array.from({ length }, (_, i) => ({ step: i + 1, loss: loss(i) }));

test("the smoothed line of a long run has exactly the points it had", () => {
  const wavy = (i: number) => 2 / (1 + i / 900) + Math.sin(i * 1.7) / 5;
  const holes = (i: number) => (i % 13 === 5 ? Number.NaN : wavy(i));
  for (const length of [0, 1, 2, 799, 800, 801, 1601, 12_345]) {
    for (const loss of [wavy, holes, () => 1.5]) {
      for (const alpha of [0, 0.6, 0.9, 1]) {
        const data = series(length, loss);
        const was = length > 0 ? everyPoint(data, alpha) : [];
        assert.deepEqual(ema(data, alpha), was);
        assert.deepEqual(
          compressedEma(data, alpha, MAX_RENDER_POINTS),
          compressSeries(was, MAX_RENDER_POINTS),
        );
      }
    }
  }
});

test("smoothing 50,000 steps makes objects only for the points on screen", () => {
  let copies = 0;
  const data = series(50_000, (i) => i).map((point) =>
    Object.defineProperty({ loss: point.loss } as LossHistoryItem, "step", {
      enumerable: true,
      get: () => {
        copies += 1;
        return point.step;
      },
    }),
  );
  assert.equal(compressedEma(data, 0.6, MAX_RENDER_POINTS).length, 795);
  assert.equal(copies, 795);
});
