// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { diffRows } from "../src/lib/diff-rows.ts";

const brief = (diff: string) =>
  diffRows(diff).map((row) =>
    row.kind === "hunk" || row.kind === "note"
      ? `${row.kind}:${row.text}`
      : `${row.before ?? "."}/${row.after ?? "."} ${row.kind} ${row.text}`,
  );

test("git's diff reads as numbered rows without its file header", () => {
  assert.deepEqual(
    brief(
      [
        "diff --git a/app.py b/app.py",
        "index 1..2 100644",
        "--- a/app.py",
        "+++ b/app.py",
        "@@ -3,3 +3,4 @@ def load(path):",
        " a\r",
        "-- old",
        "+++ new",
        "+more",
        " z",
        "\\ No newline at end of file",
        "",
      ].join("\n"),
    ),
    [
      "hunk:def load(path):",
      "3/3 same a",
      "4/. remove - old",
      "./4 add ++ new",
      "./5 add more",
      "5/6 same z",
      "note:No newline at end of file",
    ],
  );
});

test("a hunk that names no lines has none, and the next one may", () => {
  assert.deepEqual(
    brief("--- a/x\n+++ b/x\n@@ edit 1, every match @@\n-a\n+b\n@@ -9 +9 @@ edit 2\n c"),
    ["hunk:edit 1, every match", "./. remove a", "./. add b", "hunk:edit 2", "9/9 same c"],
  );
  assert.deepEqual(brief("Binary files a/x and b/x differ"), []);
});
