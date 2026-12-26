// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { intoColumns, tileRatio } from "../src/lib/masonry.ts";

test("each tile goes under the shortest column, and equal ones keep their order", () => {
  const columns = (heights: number[]) => intoColumns(heights, 3, 10).map(({ column }) => column);
  assert.deepEqual(columns([100, 50, 200, 50, 10, 10]), [0, 1, 2, 1, 0, 1]);
  assert.deepEqual(columns([100, 100.4, 99.8, 100, 100, 100]), [0, 1, 2, 0, 1, 2]);
  assert.deepEqual(intoColumns([100, 50, 200, 50], 3, 10).at(-1), { column: 1, top: 60 });
  assert.deepEqual([tileRatio(9), tileRatio(0.1), tileRatio(1.5), tileRatio(Number.NaN)], [2.6, 0.5, 1.5, 1]);
});
