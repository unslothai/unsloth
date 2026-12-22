// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  STT_VOCABULARY_HEADER,
  sttVocabularyHeader,
} from "../src/features/settings/stores/stt-vocabulary.ts";

test("dictionary entries travel percent-encoded, blanks dropped", () => {
  const { [STT_VOCABULARY_HEADER]: value } = sttVocabularyHeader([
    " Unsloth ",
    "",
    "日本語",
  ]);
  assert.match(value, /^[\x20-\x7e]+$/);
  assert.equal(decodeURIComponent(value), "Unsloth, 日本語");
});

test("no entries send no header", () => {
  assert.deepEqual(sttVocabularyHeader([]), {});
  assert.deepEqual(sttVocabularyHeader(undefined), {});
});

test("a long dictionary is cut between entries", () => {
  const { [STT_VOCABULARY_HEADER]: value } = sttVocabularyHeader(
    Array.from({ length: 100 }, (_, i) => `${"語".repeat(20)}${i}`),
  );
  assert.ok(value.length <= 3000);
  assert.match(decodeURIComponent(value), /語\d+$/);
});
