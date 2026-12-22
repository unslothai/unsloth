// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { byColumn, cellsName, findLines, lineAt, lineStarts, nearest, percentBox } from "../src/features/browser/annotate-place.ts";

test("lines are found by height, and again after the file changes", () => {
  assert.deepEqual(lineStarts("a\n\nbc\n"), [0, 2, 3]);
  const range = (first: number) => ({ getBoundingClientRect: () => ({ top: 100 + first * 20, bottom: 120 + first * 20, height: 20, width: 50 }) }) as unknown as Range;
  for (const [y, clamp, line] of [[145, false, 2], [95, false, 0], [60, false, null], [800, false, null], [0, true, 0], [800, true, 9]] as const) {
    assert.equal(lineAt({ count: 10, range }, y, clamp), line);
  }
  const find = (text: string, first: number, wanted: string) => {
    const rows = text.split("\n");
    return findLines({ count: rows.length, text: (line) => rows[line] ?? "" }, first, first + wanted.split("\n").length - 1, wanted);
  };
  assert.equal(find("a\nb\nc", 1, "b\nc"), 1);
  assert.equal(find("new\nnew\na\nb\nc", 1, "b\nc"), 3);
  assert.equal(find("a\nb changed\nc", 1, "b\nc"), null);
  assert.equal(find(`a\n${"x".repeat(5000)}`, 1, "x".repeat(4000)), 1);
  assert.equal(nearest("one two one two", "two", 11), 12);
  assert.equal(nearest("one", "two", 0), null);
});

test("cells and areas are named by where they are", () => {
  assert.deepEqual(
    [cellsName([7, 7], ["B", "B"]), cellsName([7, 9], ["B", "C"]), cellsName([7, 7], null), cellsName(null, ["B", "B"])],
    ["B7", "B7:C9", "7:7", "B:B"],
  );
  assert.deepEqual(["AA", "B", "Z"].sort(byColumn), ["B", "Z", "AA"]);
  const rect = (left: number, top: number, width: number, height: number) => ({ left, top, width, height, right: left + width, bottom: top + height }) as DOMRect;
  const page = rect(100, 50, 400, 200);
  assert.deepEqual(percentBox(rect(150, 100, 100, 50), page), { left: 12.5, top: 25, width: 25, height: 25 });
  assert.deepEqual(percentBox(rect(0, 0, 1000, 1000), page), { left: 0, top: 0, width: 100, height: 100 });
});
