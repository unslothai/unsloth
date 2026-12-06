// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A warmup that starts at 0 padded the learning-rate axis below zero (-6e-6 ticks).

import assert from "node:assert/strict";
import test from "node:test";

import { buildYDomain } from "../src/features/studio/sections/charts/utils.ts";
import { readText } from "./helpers/kit.ts";

test("a floored domain never pads below the floor", () => {
  const [low, high] = buildYDomain([0, 2e-5, 5e-5, 2e-6], 0);
  assert.equal(low, 0);
  assert.ok(high > 5e-5);
  assert.deepEqual(buildYDomain([0, 0], 0)[0], 0);
  assert.deepEqual(buildYDomain([], 0), [0, 1]);
});

test("without a floor the padding is unchanged", () => {
  const [low] = buildYDomain([0, 5e-5]);
  assert.ok(low < 0);
  // A series that already dips below the floor keeps its own padding.
  assert.ok(buildYDomain([-1, 1], 0)[0] < -1);
});

test("the learning-rate chart asks for the 0 floor", () => {
  const source = readText("../src/features/studio/sections/charts-content.tsx");
  assert.match(
    source,
    /buildYDomain\(applyOutlierCap\(visibleLrDisplayValues, lrOutlierMode\), 0\)/,
  );
});
