// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  chatImportOrder,
  isChatImportName,
} from "../src/features/chat/utils/chat-import-names.ts";

test("only chat exports outside hidden folders are imported", () => {
  assert.equal(isChatImportName("chats/conversations.JSON"), true);
  assert.equal(isChatImportName("notes\\day.markdown"), true);
  assert.equal(isChatImportName("export/photo.png"), false);
  assert.equal(isChatImportName("repo/.git/config.json"), false);
  assert.equal(isChatImportName(".DS_Store"), false);
  assert.equal(isChatImportName("README"), false);
});

// Desktop Path.extension() is empty without a dot, so a file named "json" is not a chat export.
test("an extensionless name is not treated as a chat export", () => {
  for (const name of ["json", "csv", "md", "zip", "JSON", "folder/csv"]) {
    assert.equal(isChatImportName(name), false, name);
  }
  assert.equal(isChatImportName("chat.json"), true);
  assert.equal(isChatImportName("notes.markdown"), true);
});

test("a folder imports in path order", () => {
  const picked = ["b/2.md", "a.csv", "b/1.jsonl", "b/skip.txt", "json"].map(
    (path) => ({
      path,
    }),
  );
  assert.deepEqual(
    chatImportOrder(picked).map(({ path }) => path),
    ["a.csv", "b/1.jsonl", "b/2.md"],
  );
});
