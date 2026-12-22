// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { diffRows, sideBySide, sourceLines, withoutWhitespaceChanges } from "../src/lib/diff-rows.ts";
import { changedWords, markedPieces } from "../src/lib/word-diff.ts";
import { readSrcAsync } from "./helpers/kit.ts";

const brief = (diff: string) =>
  diffRows(diff).map((row) =>
    row.kind === "hunk" || row.kind === "note" ? `${row.kind}:${row.text}` : `${row.before ?? "."}/${row.after ?? "."} ${row.kind} ${row.text}`,
  );

test("git's diff reads as numbered rows without its file header", () => {
  const header = "diff --git a/app.py b/app.py\nindex 1..2 100644\n--- a/app.py\n+++ b/app.py\n";
  assert.deepEqual(brief(`${header}@@ -3,3 +3,4 @@ def load(path):\n a\r\n-- old\n+++ new\n+more\n z\n\\ No newline at end of file\n`), [
    "hunk:def load(path):",
    "3/3 same a",
    "4/. remove - old",
    "./4 add ++ new",
    "./5 add more",
    "5/6 same z",
    "note:No newline at end of file",
  ]);
  assert.deepEqual(brief("Binary files a/x and b/x differ"), []);
  assert.deepEqual(brief("@@ edit 1, every match @@\n-a\n@@ -9 +9 @@ edit 2\n c"), ["hunk:edit 1, every match", "./. remove a", "hunk:edit 2", "9/9 same c"]);
});

const gaps = (diff: string) => diffRows(diff).flatMap((row) => (row.kind === "hunk" ? [[row.skipped, row.context]] : []));

test("each hunk counts the unmodified lines above it, until an edit goes back up the file", () => {
  assert.deepEqual(gaps("@@ -4,2 +4,3 @@ def a():\n x\n+y\n z\n@@ -10 +11 @@ edit 2\n-q\n+r"), [[3, "def a():"], [4, ""]]);
  assert.deepEqual(gaps("@@ -0,0 +1 @@\n+a"), [[0, ""]]);
  assert.deepEqual(gaps("@@ -9 +9 @@ edit 1\n-a\n+b\n@@ -2 +2 @@ edit 2\n-c\n+d\n@@ -20 +20 @@ edit 3\n-e\n+f"), [[8, ""], [null, ""], [null, ""]]);
  assert.deepEqual(gaps("@@ edit 1 @@\n-a\n+b"), [[null, ""]]);
});

test("left-out lines open only from a file the diff still fits", () => {
  const rows = diffRows("@@ -2,2 +2,2 @@\n-b\n+B\n c");
  assert.deepEqual(sourceLines(rows, "a\r\nB\r\nc\r\nd\r\n"), ["a", "B", "c", "d"]);
  for (const changed of ["a\nb\nc\nd", "B\nc", undefined]) assert.equal(sourceLines(rows, changed), null);
  assert.equal(sourceLines(diffRows("@@ edit 1 @@\n+B"), "B"), null);
});

test("spacing changes can read as unchanged, and side by side leaves the longer side facing nothing", () => {
  const rows = diffRows(["@@ -1,5 +1,6 @@", " top", "-  a()", "-old()", "+    a()", "+new()", "+more()", " end", "-gone()"].join("\n"));
  const shown = withoutWhitespaceChanges(rows);
  assert.deepEqual(shown.slice(1).map((row) => row.kind), ["same", "same", "remove", "add", "add", "same", "remove"]);
  assert.deepEqual(shown[2], { kind: "same", text: "    a()", before: 2, after: 2 });
  const pairs = sideBySide(rows).map(({ left, right, full }) => full ?? [left, right]);
  assert.deepEqual(pairs, [0, [1, 1], [2, 4], [3, 5], [null, 6], [7, 7], [8, null]]);
});

test("only the words that changed are marked; unlike and very long lines are left alone", () => {
  for (const [before, after, expected] of [
    ["el = make('div');", "el = make('span');", [["div"], ["span"]]],
    ["return total(df)", "return total(df, by month)", [[], [", by month"]]],
    ["import os", "print(total / count)", null],
    ["a ".repeat(500), "a ".repeat(499), null],
  ] as const) {
    const words = changedWords(before, after);
    const cut = (text: string, ranges: readonly (readonly [number, number])[]) => ranges.map(([start, end]) => text.slice(start, end));
    assert.deepEqual(words && [cut(before, words.before), cut(after, words.after)], expected);
  }
});

test("a mark inside a token splits it and loses no text", () => {
  const token = (content: string, color: number) => ({ content, color });
  assert.deepEqual(markedPieces([token("abc", 1), token("def", 2)], [[1, 4]]), [
    { marked: false, tokens: [token("a", 1)] },
    { marked: true, tokens: [token("bc", 1), token("d", 2)] },
    { marked: false, tokens: [token("ef", 2)] },
  ]);
});

test("a diff the server cut off ends in a note, and nothing under it reads as unmodified", async () => {
  assert.deepEqual(diffRows("@@ -1,9 +1,9 @@\n a\n+b\n\\ cut").at(-1), { kind: "note", text: "cut" });
  assert.match(await readSrcAsync("components/diff-view.tsx"), /rows\.at\(-1\)\?\.kind === "note"[\s\S]*?rows === all && !ends/);
  assert.match(await readSrcAsync("features/chat/components/chat-files-menu.tsx"), /read\.truncated[\s\S]*?translate\("chatExtras\.edits\.cutOff"\)/);
  assert.doesNotMatch(await readSrcAsync("features/chat/components/edits-panel.tsx"), /getProjectFileDiff\(/);
});
