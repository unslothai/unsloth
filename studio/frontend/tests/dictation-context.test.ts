// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { fitDictationToContext } from "../src/features/chat/adapters/dictation-text.ts";

// Re-dictation that fixes words in existing text follows that text's casing and punctuation.
test("dictation adapts to surrounding sentence context", () => {
  assert.equal(
    fitDictationToContext("Hello world. ", "how are you"),
    "How are you?",
  );
  assert.equal(
    fitDictationToContext("This is a ", "Wrong"),
    "wrong",
  );
  assert.equal(fitDictationToContext("Hello.", ". Next sentence"), "Next sentence");
  assert.equal(fitDictationToContext("", "hello world"), "hello world");
});
