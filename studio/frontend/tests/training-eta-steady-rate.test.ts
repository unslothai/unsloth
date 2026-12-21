// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import assert from "node:assert/strict";
import test from "node:test";

import {
  etaStepsPerSecond,
  sessionStepsPerSecond,
} from "../src/features/studio/sections/progress-section-lib.ts";

test("steps/s follows the backend ETA, which leaves out the first step's compile time", () => {
  // Qwen4-35B GGUF on an RTX 5090: about 400 s to step 1, then 30 s a step; 5 of 60 steps done at 520 s.
  assert.equal(etaStepsPerSecond(5, 60, 55 * 30), 1 / 30);
  // The plain session average it replaces read 0.01 steps/s there.
  assert.equal(sessionStepsPerSecond(5, 0, 520)?.toFixed(2), "0.01");
});

test("no ETA, no step left or a bad ETA falls back to the session average", () => {
  assert.equal(etaStepsPerSecond(60, 60, 0), null);
  assert.equal(etaStepsPerSecond(5, 60, null), null);
  assert.equal(etaStepsPerSecond(5, 60, undefined), null);
  assert.equal(etaStepsPerSecond(5, 60, 0), null);
  assert.equal(etaStepsPerSecond(5, 60, Number.NaN), null);
});
