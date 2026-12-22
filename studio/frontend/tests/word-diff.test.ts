// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { diffRows } from "../src/lib/diff-rows.ts";
import {
  changedWords,
  markedPieces,
  wordRanges,
} from "../src/lib/word-diff.ts";

const marked = (before: string, after: string) => {
  const words = changedWords(before, after);
  return (
    words && [
      words.before.map(([start, end]) => before.slice(start, end)),
      words.after.map(([start, end]) => after.slice(start, end)),
    ]
  );
};

test("only the words that changed are marked, and neighbours read as one change", () => {
  assert.deepEqual(marked("el = make('div');", "el = make('span');"), [
    ["div"],
    ["span"],
  ]);
  assert.deepEqual(marked("return total(df)", "return total(df, by month)"), [
    [],
    [", by month"],
  ]);
  assert.deepEqual(marked("größe = lade(datei)", "größen = lade(datei)"), [
    ["größe"],
    ["größen"],
  ]);
});

test("unlike lines and very long ones are left to their row colour", () => {
  assert.equal(marked("import os", "print(total / count)"), null);
  assert.equal(marked("", "a"), null);
  assert.equal(marked("a ".repeat(500), "a ".repeat(499)), null);
});

test("removed lines pair in order with the added lines right after them", () => {
  const rows = diffRows(
    "@@ -1,3 +1,4 @@\n-x = one(1)\n-y = two(2)\n+x = one(9)\n+y = two(8)\n+z = 3\n same\n+x = one(1)",
  );
  assert.deepEqual([...wordRanges(rows).keys()].sort(), [1, 2, 3, 4]);
  assert.deepEqual(wordRanges(rows).get(3), [[8, 9]]);
});

test("a mark inside a token splits it and loses no text", () => {
  const tokens = [
    { content: "abc", color: 1 },
    { content: "def", color: 2 },
  ];
  assert.deepEqual(markedPieces(tokens, [[1, 4]]), [
    { marked: false, tokens: [{ content: "a", color: 1 }] },
    {
      marked: true,
      tokens: [
        { content: "bc", color: 1 },
        { content: "d", color: 2 },
      ],
    },
    { marked: false, tokens: [{ content: "ef", color: 2 }] },
  ]);
});
