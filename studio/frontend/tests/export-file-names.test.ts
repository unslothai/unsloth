// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  safeFileName,
  zipEntryPaths,
} from "../src/features/chat/utils/export-file-names.ts";

test("titles become file names every OS accepts", () => {
  assert.equal(safeFileName('Fix: "a/b" <now>?'), "Fix a b now");
  assert.equal(safeFileName("  ...  "), "chat");
  assert.equal(safeFileName("Ends with dots..."), "Ends with dots");
  assert.equal(safeFileName("CON"), "CON_");
  assert.equal(safeFileName("CON.txt"), "CON_.txt");
  assert.equal(safeFileName("nul.logs"), "nul_.logs");
  assert.equal(safeFileName("COM1"), "COM1_");
  assert.equal(safeFileName("COM¹"), "COM¹_");
  assert.equal(safeFileName("COM¹.txt"), "COM¹_.txt");
  assert.equal(safeFileName("LPT¹.txt"), "LPT¹_.txt");
  assert.equal(safeFileName("console.log"), "console.log");
  assert.equal(safeFileName("x".repeat(200)).length, 80);
});

test("per-chat zips use titles, project folders and numbered duplicates", () => {
  const paths = zipEntryPaths(
    [
      { id: "a", title: "Same" },
      { id: "b", title: "same" },
      { id: "c", title: "Same", folder: "Codex · app" },
      { id: "d", title: "" },
    ],
    "md",
  );
  assert.deepEqual(
    [...paths.values()],
    ["Same.md", "same (2).md", "Codex · app/Same.md", "chat.md"],
  );
});
