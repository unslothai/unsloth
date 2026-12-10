// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type TurnEnd = typeof import("../src/features/chat/voice/turn-end.ts");
const load = () =>
  loadWithStubs<TurnEnd>(
    new URL("../src/features/chat/voice/turn-end.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: () => Promise.reject(new Error("unused")),
      },
    },
  );

test("a transcript ending on a question mark reads as a finished turn", async () => {
  const { readsAsQuestion } = await load();
  for (const text of [
    "When did the first moon landing happen, and what time was it?",
    "What's my name? ",
    'He said "really?"',
    "你叫什么名字？",
    "ما هو اسمي؟",
    "what's the capital of france?",
    "Where are you from?",
  ]) {
    assert.ok(readsAsQuestion(text), text);
  }
  for (const text of ["What I want is", "Is it?  And then", "Thanks.", ""]) {
    assert.ok(!readsAsQuestion(text), text);
  }
});

// Smart-Turn said p=0.52 (under the 0.6 bar) on these; a "?" alone must not send the first half.
test("a fragment the transcriber marked with a question mark does not end the turn", async () => {
  const { readsAsQuestion } = await load();
  for (const text of ["what does?", "can you just?", "Can you tell me the?", "really?", "and you?"]) {
    assert.ok(!readsAsQuestion(text), text);
  }
});
