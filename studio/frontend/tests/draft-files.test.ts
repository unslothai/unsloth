// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createAnnotationsFile } from "../src/features/chat/utils/document-annotations.ts";
import { draftFiles, keepDraftFiles, sameFile } from "../src/features/chat/utils/draft-files.ts";
import { ACCOUNT_DATABASES, DRAFT_FILES_DATABASE } from "../src/lib/account-transition.ts";

const file = (name: string, text = "x", lastModified = 1) => new File([text], name, { lastModified });

test("a draft's files last while the tab does, even where a browser stores none", async () => {
  const kept = [file("a.txt"), file("b.pdf")];
  await keepDraftFiles("chat-draft:one", kept);
  assert.deepEqual(await draftFiles("chat-draft:one"), kept);
  assert.deepEqual(await draftFiles("chat-draft:two"), []);
  await keepDraftFiles("chat-draft:one", []);
  assert.deepEqual(await draftFiles("chat-draft:one"), []);
});

test("a file read back from storage is known to be the one on screen", () => {
  assert.ok(sameFile(file("a.txt"), file("a.txt")));
  assert.ok(!sameFile(file("a.txt"), file("b.txt")));
  assert.ok(!sameFile(file("a.txt"), file("a.txt", "xy")));
  assert.ok(!sameFile(file("a.txt"), file("a.txt", "x", 2)));
  const marks = (request: string) => createAnnotationsFile({ file: "a.pdf", items: [{ quote: "q", request }] });
  assert.ok(sameFile(marks("one"), marks("one")));
  assert.ok(!sameFile(marks("one"), marks("two")));
});

test("another account never gets them", () => {
  assert.ok((ACCOUNT_DATABASES as readonly string[]).includes(DRAFT_FILES_DATABASE));
});
