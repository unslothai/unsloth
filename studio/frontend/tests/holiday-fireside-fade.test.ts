// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { FIRESIDE_FADE, fadeAlpha } from "../src/features/holiday/fireside-embers.ts";

test("the ember canvas fades by the same stops as the glow's CSS mask", () => {
  const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8");
  const rule = /\.holiday-fireside-glow \{\s*mask-image: linear-gradient\(to top, ([^;]+)\);/.exec(css);
  assert.ok(rule, "the .holiday-fireside-glow mask is gone");
  const stops = rule[1].split(/,\s*(?![^()]*\))/).map((stop) => {
    const m = /^(#000|transparent|rgb\(0 0 0 \/ ([\d.]+)\)) ([\d.]+)%$/.exec(stop.trim());
    assert.ok(m, `unexpected stop ${stop}`);
    const alpha = m[1] === "#000" ? 1 : m[1] === "transparent" ? 0 : Number(m[2]);
    return [Number(m[3]) / 100, alpha];
  });
  assert.deepEqual(stops, FIRESIDE_FADE);
  // and nothing masks the container over the canvas again (a per-frame offscreen surface)
  assert.doesNotMatch(css, /\.holiday-fireside \{[^}]*mask-image/);
});

test("the fade is linear between its stops and clamps outside", () => {
  for (const [at, alpha] of FIRESIDE_FADE) {
    assert.ok(Math.abs(fadeAlpha(FIRESIDE_FADE, at) - alpha) < 1e-9);
  }
  assert.ok(Math.abs(fadeAlpha(FIRESIDE_FADE, 0.11) - 0.925) < 1e-9);
  assert.equal(fadeAlpha(FIRESIDE_FADE, -0.5), 1);
  assert.equal(fadeAlpha(FIRESIDE_FADE, 1.5), 0);
});
