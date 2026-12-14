// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  ideogram46SourceSize,
  matchSizeChoosable,
} from "../src/features/images/edit-conditioning.ts";

test("Ideogram 4.6 matches Image 1 on its 32 px reference grid (the backend's reference_snap_size)", () => {
  assert.deepEqual(ideogram46SourceSize(1000, 750), { width: 992, height: 736 });
  assert.deepEqual(ideogram46SourceSize(1024, 1024), { width: 1024, height: 1024 });
  // area capped at 4096 x 4096, aspect kept
  assert.deepEqual(ideogram46SourceSize(8192, 4096), { width: 5792, height: 2880 });
  assert.equal(matchSizeChoosable("ideogram-4.6"), false);
  assert.equal(matchSizeChoosable("ideogram-4"), true);
});
