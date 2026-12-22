// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { draftFiles, keepDraftFiles, sameFile, unsentFiles } from "../src/features/chat/utils/draft-files.ts";
import { ACCOUNT_DATABASES, DRAFT_FILES_DATABASE } from "../src/lib/account-transition.ts";

const file = (name: string, text = "x") => new File([text], name, { lastModified: 1 });

test("a draft's files are kept per chat until sent, and cleared on an account switch", async () => {
  const [zip, text] = [file("a.zip"), file("b.txt")];
  await keepDraftFiles("one", [zip, text]);
  assert.deepEqual([await draftFiles("one"), await draftFiles("two")], [[zip, text], []]);
  assert.deepEqual(unsentFiles("one", [text], [zip]), [text, zip], "one that cannot be attached yet stays");
  await keepDraftFiles("one", []);
  assert.deepEqual(unsentFiles("one", [], [zip]), []);
  assert.ok((ACCOUNT_DATABASES as readonly string[]).includes(DRAFT_FILES_DATABASE));
  assert.deepEqual([sameFile(file("a"), file("a")), sameFile(file("a"), file("a", "xy"))], [true, false]);
});
