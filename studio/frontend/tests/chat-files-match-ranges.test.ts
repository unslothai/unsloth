// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { matchRanges } from "../src/features/chat/lib/match-ranges.ts";

test("search terms mark every match in a file name, merged and in order", () => {
  assert.deepEqual(matchRanges("train_train.py", "TRAIN"), [
    [0, 5],
    [6, 11],
  ]);
  assert.deepEqual(matchRanges("loss_curve.png", "curve loss"), [
    [0, 4],
    [5, 10],
  ]);
  assert.deepEqual(matchRanges("aaa", "aa a"), [[0, 3]]);
  assert.deepEqual(matchRanges("résumé.md", "resume"), [[0, 6]]);
  assert.deepEqual(matchRanges("notes.md", ""), []);
  assert.deepEqual(matchRanges("notes.md", "csv"), []);
});
