// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The expanded heatmap mounts a second set of replay controls. Each set owned a timer, so
// expanding during replay showed "Play" while frames advanced and could not pause them.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("replay controls hold no timer and both training views own one player", () => {
  const heatmap = readSrc("features/studio/sections/neuron-heatmap-section.tsx");
  assert.doesNotMatch(heatmap, /setInterval|setTimeout|useReplay\(/);
  assert.match(heatmap, /<ReplayControls replay=\{replay\}/);
  for (const view of ["historical-training-view", "live-training-view"]) {
    const src = readSrc(`features/studio/${view}.tsx`);
    assert.equal(src.match(/useReplay\(/g)?.length, 1, view);
    assert.equal(src.match(/replay=\{replay\}/g)?.length, 2, view);
  }
});
