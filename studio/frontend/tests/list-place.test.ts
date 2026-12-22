// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { offsetOfPlace, placeAt } from "../src/components/file-viewer/list-place.ts";

test("a zoom keeps the same spot of the same page at the top", () => {
  const list = (sizeOf: (index: number) => number) => ({
    getVirtualItemForOffset: (offset: number) => {
      let [index, start] = [0, 24];
      while (start + sizeOf(index) <= offset) start += sizeOf(index++);
      return { index, start, size: sizeOf(index) };
    },
  }) as Parameters<typeof placeAt>[0];
  const small = (index: number) => (index % 3 ? 716 : 516);
  const large = (index: number) => (index % 3 ? 1416 : 1016);
  for (const offset of [0, 24, 300, 541, 9999]) {
    const zoomed = offsetOfPlace(placeAt(list(small), offset), 24, large);
    if (offset >= 24) assert.ok(Math.abs(offsetOfPlace(placeAt(list(large), zoomed), 24, small) - offset) < 1e-6);
    else assert.equal(zoomed, 0);
  }
  assert.equal(offsetOfPlace(null, 24, small), 0);
});
