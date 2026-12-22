// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createAnnotationsFile } from "../src/features/chat/utils/document-annotations.ts";
import { draftFiles, draftFilesRead, keepDraftFiles, sameFile, unsentFiles } from "../src/features/chat/utils/draft-files.ts";
import { ACCOUNT_DATABASES, DRAFT_FILES_DATABASE } from "../src/lib/account-transition.ts";

const file = (name: string, text = "x", lastModified = 1) => new File([text], name, { lastModified });

test("a draft's files are kept per chat, and cleared on an account switch", async () => {
  const kept = [file("a.txt"), file("b.pdf")];
  await keepDraftFiles("one", kept);
  assert.deepEqual(await draftFiles("one"), kept);
  assert.equal(draftFilesRead("two"), false);
  assert.deepEqual(await draftFiles("two"), []);
  assert.equal(draftFilesRead("two"), true);
  await keepDraftFiles("one", []);
  assert.deepEqual(await draftFiles("one"), []);
  assert.ok((ACCOUNT_DATABASES as readonly string[]).includes(DRAFT_FILES_DATABASE));
});

test("a file that cannot be attached yet stays in the draft until it is sent", async () => {
  const [zip, text] = [file("a.zip"), file("b.txt")];
  await keepDraftFiles("zip", [zip, text]);
  assert.deepEqual(unsentFiles("zip", [text], [zip]), [text, zip]);
  await keepDraftFiles("zip", []);
  assert.deepEqual(unsentFiles("zip", [], [zip]), []);
});

test("a file read back from storage is known to be the one on screen", () => {
  assert.ok(sameFile(file("a"), file("a")));
  for (const other of [file("b"), file("a", "xy"), file("a", "x", 2)]) assert.ok(!sameFile(file("a"), other));
  const marks = (request: string) => createAnnotationsFile({ file: "a", items: [{ quote: "q", request }] });
  assert.ok(sameFile(marks("one"), marks("one")));
  assert.ok(!sameFile(marks("one"), marks("two")));
});
