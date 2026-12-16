// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { smoothSeries } from "../src/features/studio/sections/charts/utils.ts";

test("an unscored step (null) is no point for the trend, not a 0", () => {
  const rows = [
    { step: 1, r: 1 },
    { step: 2, r: null },
    { step: 3, r: 1 },
  ];
  const out = smoothSeries(rows, "r", 0.5);
  assert.equal(out[1], undefined);
  assert.equal(out[2], 1);
});

test("RL series break at an unscored step and the header skips it", () => {
  const src = readFileSync(
    new URL("../src/features/studio/sections/charts/rl-charts.tsx", import.meta.url),
    "utf8",
  );
  assert.match(src, /data=\{rows\.filter\(\(row\) => row\[`s\$\{i\}`\] !== undefined\)\}/);
  assert.match(src, /dataKey=\{`s\$\{i\}`\}[\s\S]{0,400}connectNulls=\{false\}/);
  assert.match(src, /\.find\(\(value\) => typeof value === "number"\)/);
});
