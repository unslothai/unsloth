// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { byColumn, cellsName, findLines, lineAt, lineStarts, nearest, percentBox } from "../src/features/browser/annotate-place.ts";

const view = (text: string) => {
  const rows = text.split("\n");
  return { count: rows.length, text: (line: number) => rows[line] ?? "" };
};

test("a file's lines start after each newline, and a last one starts none", () => {
  assert.deepEqual(lineStarts("a\n\nbc\n"), [0, 2, 3]);
  assert.deepEqual(lineStarts("a"), [0]);
});

test("a height picks one line, and never the whole file", () => {
  // Ten lines of 20px from 100, the third a blank line with no width.
  const lines = {
    count: 10,
    range: (first: number) =>
      ({ getBoundingClientRect: () => ({ top: 100 + first * 20, bottom: 120 + first * 20, height: 20, width: first === 2 ? 0 : 50 }) }) as unknown as Range,
  };
  assert.equal(lineAt(lines, 100), 0);
  assert.equal(lineAt(lines, 145), 2);
  assert.equal(lineAt(lines, 95), 0);
  assert.equal(lineAt(lines, 60), null);
  assert.equal(lineAt(lines, 299), 9);
  assert.equal(lineAt(lines, 800), null);
  // A drag past either end stops at it.
  assert.equal(lineAt(lines, 0, true), 0);
  assert.equal(lineAt(lines, 800, true), 9);
  assert.equal(lineAt({ ...lines, count: 0 }, 100, true), null);
});

test("marked lines are found where they were, else at the nearest place they moved to", () => {
  assert.equal(findLines(view("a\nb\nc"), 1, 2, "b\nc"), 1);
  assert.equal(findLines(view("new\nnew\na\nb\nc"), 1, 2, "b\nc"), 3);
  assert.equal(findLines(view("b\nx\nb\nx\nx\nx\nb"), 3, 3, "b"), 2);
  assert.equal(findLines(view("a\nb changed\nc"), 1, 2, "b\nc"), null);
  assert.equal(findLines(view("a"), 1, 2, "b\nc"), null);
  // A long run is kept by its opening.
  const long = "x".repeat(5000);
  assert.equal(findLines(view(`a\n${long}\nend`), 1, 2, long.slice(0, 4000)), 1);
  assert.equal(findLines(view(`${long}`), 0, 0, long.slice(0, 4000)), 0);
});

test("text that moved is found closest to where it was", () => {
  assert.equal(nearest("one two one two", "two", 11), 12);
  assert.equal(nearest("one two one two", "two", 5), 4);
  assert.equal(nearest("one", "two", 0), null);
  assert.equal(nearest("a  b", " ", 1), null);
});

test("cells are named as a spreadsheet names them", () => {
  assert.equal(cellsName([7, 7], ["B", "B"]), "B7");
  assert.equal(cellsName([7, 9], ["B", "C"]), "B7:C9");
  assert.equal(cellsName([7, 7], null), "7:7");
  assert.equal(cellsName(null, ["B", "B"]), "B:B");
  assert.deepEqual(["AA", "B", "Z", "A"].sort(byColumn), ["A", "B", "Z", "AA"]);
});

test("an area is in percent of what it is on, and stays inside it", () => {
  const rect = (left: number, top: number, width: number, height: number) =>
    ({ left, top, width, height, right: left + width, bottom: top + height }) as DOMRect;
  assert.deepEqual(percentBox(rect(150, 100, 100, 50), rect(100, 50, 400, 200)), { left: 12.5, top: 25, width: 25, height: 25 });
  assert.deepEqual(percentBox(rect(0, 0, 1000, 1000), rect(100, 50, 400, 200)), { left: 0, top: 0, width: 100, height: 100 });
});
