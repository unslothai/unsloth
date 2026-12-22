// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { offsetOfPlace, placeAt } from "../src/components/file-viewer/list-place.ts";

const START = 24;
/** Rows laid end to end, as a virtualizer reports them. */
function list(sizeOf: (index: number) => number, count = 20) {
  const items = Array.from({ length: count }, (_, index) => ({ index, start: 0, size: sizeOf(index) }));
  let start = START;
  for (const item of items) {
    item.start = start;
    start += item.size;
  }
  return {
    getVirtualItemForOffset: (offset: number) => [...items].reverse().find((item) => item.start <= offset) ?? items[0],
  } as Parameters<typeof placeAt>[0];
}

test("a zoom keeps the same spot of the same page at the top", () => {
  const small = (index: number) => (index % 3 === 0 ? 500 : 700) + 16;
  const large = (index: number) => (index % 3 === 0 ? 1000 : 1400) + 16;
  for (const offset of [24, 300, 541, 4000, 9999]) {
    const place = placeAt(list(small), offset);
    const after = offsetOfPlace(place, START, large);
    const again = placeAt(list(large), after);
    assert.equal(again?.index, place?.index);
    assert.ok(Math.abs((again?.into ?? 0) - (place?.into ?? 0)) < 1e-9);
    assert.ok(Math.abs(offsetOfPlace(again, START, small) - offset) < 1e-6);
  }
});

test("the top stays the top, and a list never scrolled starts there", () => {
  const size = () => 100;
  assert.equal(offsetOfPlace(placeAt(list(size), 0), START, size), 0);
  assert.equal(offsetOfPlace(null, START, size), 0);
});
