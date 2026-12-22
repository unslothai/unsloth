// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  diffRows,
  sideBySide,
  withoutWhitespaceChanges,
} from "../src/lib/diff-rows.ts";

const rows = diffRows(
  [
    "@@ -1,5 +1,6 @@",
    " top",
    "-  a()",
    "-old()",
    "+    a()",
    "+new()",
    "+more()",
    " end",
    "-gone()",
  ].join("\n"),
);
const text = (row: (typeof rows)[number]) =>
  "text" in row ? `${row.kind[0]} ${row.text}` : "";

test("a line that only changed its spacing reads as unchanged, with both its numbers", () => {
  const shown = withoutWhitespaceChanges(rows);
  assert.deepEqual(shown.slice(1).map(text), [
    "s top",
    "s     a()",
    "r old()",
    "a new()",
    "a more()",
    "s end",
    "r gone()",
  ]);
  assert.deepEqual(shown[2], {
    kind: "same",
    text: "    a()",
    before: 2,
    after: 2,
  });
  assert.deepEqual(withoutWhitespaceChanges(shown), shown);
});

test("side by side pairs old lines with new ones and leaves the longer side facing nothing", () => {
  const seen = sideBySide(rows).map(
    ({ left, right, full }) => full ?? [left, right],
  );
  assert.deepEqual(seen, [
    0,
    [1, 1],
    [2, 4],
    [3, 5],
    [null, 6],
    [7, 7],
    [8, null],
  ]);
});
