// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  type Flake,
  flakeAt,
  makeFlakes,
} from "../src/features/holiday/snow-engine.ts";

test("a flake moves down by its speed in px/s, whatever the window height", () => {
  const f: Flake = { x: 0.5, seed: 0.1, depth: 0.5, speed: 60 };
  for (const h of [600, 1080, 2160]) {
    const [, y0] = flakeAt(f, 10, 1200, h, 0);
    const [, y1] = flakeAt(f, 11, 1200, h, 0);
    assert.ok(Math.abs(y1 - y0 - 60) < 1e-6, `h=${h}: moved ${y1 - y0}`);
  }
});

test("flakes wrap on both axes and never leave the padded window, so a gust never empties a side", () => {
  const flakes = makeFlakes(200);
  for (const t of [0, 3.3, 47, 600, 86_400]) {
    for (const f of flakes) {
      const [x, y] = flakeAt(f, t, 1280, 800);
      assert.ok(x >= -30 && x < 1280 + 30, `x=${x} at t=${t}`);
      assert.ok(y >= -30 && y < 800 + 30, `y=${y} at t=${t}`);
    }
  }
});

test("the snow globe's flakes write to the array three.js renders", () => {
  // Float32BufferAttribute copies its input, so stepping `pos` would leave the drawn snow frozen.
  const src = readFileSync(
    new URL("../src/features/holiday/snow-globe.ts", import.meta.url),
    "utf8",
  );
  assert.match(src, /new BufferAttribute\(pos, 3\)/);
  assert.doesNotMatch(src, /Float32BufferAttribute\(pos/);
});
