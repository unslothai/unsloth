// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  type Flake,
  flakeAt,
  flakeSize,
  landing,
  makeFlakes,
} from "../src/features/holiday/snow-engine.ts";

test("every flake falls at a visible pace: even the slowest crosses a 1080p window in under a minute", () => {
  const flakes = makeFlakes(500);
  for (const f of flakes) {
    assert.ok(f.speed >= 22 && f.speed <= 125, `speed ${f.speed}`);
  }
  const slowest = Math.min(...flakes.map((f) => f.speed));
  assert.ok((1080 + 60) / slowest < 60);
});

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

test("band flakes fall gently, so a 300px band takes a few seconds to cross", () => {
  for (const f of makeFlakes(500, true)) {
    assert.ok(f.speed >= 14 && f.speed <= 52, `speed ${f.speed}`);
  }
});

test("flakes are small crystals: 5px far away, at most 11px up close", () => {
  assert.equal(flakeSize(0), 5);
  assert.equal(flakeSize(1), 11);
  for (const f of makeFlakes(200)) {
    assert.ok(flakeSize(f.depth) >= 5 && flakeSize(f.depth) <= 11);
  }
});

test("a band flake fades out over the last 10px, as it settles on the snowcap", () => {
  assert.equal(landing(0, 300), 1);
  assert.equal(landing(290, 300), 1);
  assert.equal(landing(295, 300), 0.5);
  assert.equal(landing(300, 300), 0);
  assert.equal(landing(320, 300), 0);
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
