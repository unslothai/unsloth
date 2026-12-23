// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { drawnShare } from "../src/features/browser/annotate-picture.ts";
import { cellsName, findLines, lineAt, locationNow, percentBox } from "../src/features/browser/annotate-place.ts";

test("lines are found by height, and again after the file changes", () => {
  const range = (first: number) => ({ getBoundingClientRect: () => ({ top: 100 + first * 20, bottom: 120 + first * 20, height: 20 }) }) as unknown as Range;
  assert.deepEqual([145, 60].map((y) => lineAt({ count: 10, range }, y)), [2, null]);
  const find = (rows: string[]) => findLines({ count: rows.length, text: (line) => rows[line] ?? "" }, 1, 2, "b\nc");
  assert.deepEqual([find(["new", "new", "a", "b", "c"]), find(["a", "changed", "c"])], [3, null]);
  const view = { count: 9, text: () => "", range, place: (first: number, last: number) => ({ lines: [first + 1, last + 1] as [number, number] }) };
  assert.deepEqual(locationNow({ kind: "lines", view, first: 25, last: 26 }, { lines: [16, 17] }), { lines: [26, 27] });
});

test("cells and areas are named by where they are, and a chart is told from bare paper", () => {
  assert.deepEqual([cellsName([7, 9], ["B", "C"]), cellsName(null, ["B", "B"])], ["B7:C9", "B:B"]);
  const rect = (left: number, top: number, width: number, height: number) => ({ left, top, width, height, right: left + width, bottom: top + height }) as DOMRect;
  assert.deepEqual(percentBox(rect(150, 100, 100, 50), rect(100, 50, 400, 200)), { left: 12.5, top: 25, width: 25, height: 25 });
  const [paper, bar, text] = [[255, 255, 255, 255], [40, 120, 200, 255], [0, 0, 0, 0]];
  assert.deepEqual([drawnShare([paper!, paper!, paper!, bar!].flat()), drawnShare([paper!, text!].flat())], [0.25, 0]);
});
