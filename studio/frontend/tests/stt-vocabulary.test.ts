// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  STT_VOCABULARY_HEADER,
  sttVocabularyHeader,
} from "../src/features/settings/stores/stt-vocabulary.ts";

test("dictionary entries travel encoded, and a long list is cut between them", () => {
  const encode = (words: string[]) =>
    sttVocabularyHeader(words)[STT_VOCABULARY_HEADER];
  assert.equal(encode([" Unsloth ", "", "語"]), "Unsloth%2C%20%E8%AA%9E");
  assert.deepEqual(sttVocabularyHeader([]), {});
  const long = encode(Array(100).fill(`${"語".repeat(20)}1`));
  assert.ok(long.length <= 3000);
  assert.match(decodeURIComponent(long), /語1$/);
});
