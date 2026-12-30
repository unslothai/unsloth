// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const { formatSeconds } = await import(
  "../src/features/audio/components/waveform-peaks.ts"
);

test("durations read as m:ss", () => {
  assert.equal(formatSeconds(4.7), "0:05");
  assert.equal(formatSeconds(75), "1:15");
  assert.equal(formatSeconds(3725), "1:02:05");
  assert.equal(formatSeconds(null), "0:00");
});

test("resamplePeaks max-pools down and repeats up", async () => {
  const { resamplePeaks } = await import(
    "../src/features/audio/components/waveform-peaks.ts"
  );
  assert.deepEqual(resamplePeaks([0.1, 0.9, 0.2, 0.3], 2), [0.9, 0.3]);
  assert.deepEqual(resamplePeaks([0.4, 0.8], 4), [0.4, 0.4, 0.8, 0.8]);
  assert.deepEqual(resamplePeaks([], 3), []);
});
