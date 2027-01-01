// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { asClipIds, movedAfter } from "../src/features/video/join-clips-order.ts";

test("selected clips are joined oldest first, and only saved videos count", () => {
  const items = [
    { id: "video:c", createdAt: 3 },
    { id: "image:x", createdAt: 2 },
    { id: "video:a", createdAt: 1 },
    { id: "upload:video:y", createdAt: 0 },
  ];
  assert.deepEqual(asClipIds(items), ["a", "c"]);
});

test("a dragged clip lands after the clip it was dropped on, or in front", () => {
  const ids = ["a", "b", "c", "d"];
  assert.deepEqual(movedAfter(ids, "a", "c"), ["b", "c", "a", "d"]);
  assert.deepEqual(movedAfter(ids, "d", null), ["d", "a", "b", "c"]);
  assert.deepEqual(movedAfter(ids, "c", "a"), ["a", "c", "b", "d"]);
  assert.deepEqual(ids, ["a", "b", "c", "d"]);
});
