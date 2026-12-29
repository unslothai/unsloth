// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  beginDictationSession,
  dictationFailed,
  dictationProducedTranscript,
} from "../src/features/chat/adapters/dictation-outcome.ts";

const outcome = () => [dictationProducedTranscript(), dictationFailed()];

test("a partial transcript reports both, until the next session starts", () => {
  Object.assign(beginDictationSession(), { transcript: true, failed: true });
  assert.deepEqual(outcome(), [true, true]);
  beginDictationSession();
  assert.deepEqual(outcome(), [false, false]);
});

test("a session left transcribing does not mark the newer one", () => {
  const left = beginDictationSession();
  beginDictationSession();
  Object.assign(left, { transcript: true, failed: true });
  assert.deepEqual(outcome(), [false, false]);
});
