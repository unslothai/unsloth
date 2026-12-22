// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { diffRows } from "../src/lib/diff-rows.ts";
import { changedWords, markedPieces, wordRanges } from "../src/lib/word-diff.ts";

test("only the words that changed are marked; unlike and very long lines are left alone", () => {
  for (const [before, after, expected] of [
    ["el = make('div');", "el = make('span');", [["div"], ["span"]]],
    ["return total(df)", "return total(df, by month)", [[], [", by month"]]],
    ["größe = lade(datei)", "größen = lade(datei)", [["größe"], ["größen"]]],
    ["import os", "print(total / count)", null],
    ["", "a", null],
    ["a ".repeat(500), "a ".repeat(499), null],
  ] as const) {
    const words = changedWords(before, after);
    const cut = (text: string, ranges: readonly (readonly [number, number])[]) => ranges.map(([start, end]) => text.slice(start, end));
    assert.deepEqual(words && [cut(before, words.before), cut(after, words.after)], expected);
  }
});

test("removed lines pair in order with the added lines right after them", () => {
  const ranges = wordRanges(diffRows("@@ -1,3 +1,4 @@\n-x = one(1)\n-y = two(2)\n+x = one(9)\n+y = two(8)\n+z = 3\n same\n+x = one(1)"));
  assert.deepEqual([...ranges.keys()].sort(), [1, 2, 3, 4]);
  assert.deepEqual(ranges.get(3), [[8, 9]]);
  // A new line above the changed one is skipped.
  const inserted = wordRanges(diffRows("@@ -1 +1,2 @@\n-x = one(1)\n+# a note\n+x = one(9)"));
  assert.deepEqual([...inserted.keys()].sort(), [1, 3]);
});

test("a mark inside a token splits it and loses no text", () => {
  const token = (content: string, color: number) => ({ content, color });
  assert.deepEqual(markedPieces([token("abc", 1), token("def", 2)], [[1, 4]]), [
    { marked: false, tokens: [token("a", 1)] },
    { marked: true, tokens: [token("bc", 1), token("d", 2)] },
    { marked: false, tokens: [token("ef", 2)] },
  ]);
});
