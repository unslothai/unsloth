// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { endsEarlyOnQuestion, turnCheck } from "../src/features/chat/voice/voice-mode-options.ts";

test("a fixed pause sends the turn without asking any judge", () => {
  assert.equal(turnCheck("wait", false), "none");
  assert.equal(turnCheck("wait", true), "none");
});

test("Smart Turn modes judge a silence-ended turn and check a sounded-finished one", () => {
  assert.equal(turnCheck("smartTurn", false), "judge");
  assert.equal(turnCheck("smartTurnJudge", false), "judge");
  assert.equal(turnCheck("smartTurn", true), "cutOff");
  assert.equal(turnCheck("smartTurnJudge", true), "fused");
});

test("only the smart-turn modes end early on a question; Fixed pause waits its pause", () => {
  assert.equal(endsEarlyOnQuestion("smartTurn"), true);
  assert.equal(endsEarlyOnQuestion("smartTurnJudge"), true);
  assert.equal(endsEarlyOnQuestion("wait"), false);
});

test("the question fast path in the voice loop asks the turn-ending setting", async () => {
  const { readFileSync } = await import("node:fs");
  const loop = readFileSync(new URL("../src/features/chat/adapters/studio-voice-loop-adapter.ts", import.meta.url), "utf8");
  assert.match(loop, /const onQuestion = !bargedIn && endsEarlyOnQuestion\(ports\.settings\(\)\.turnEnding\);/);
  assert.match(loop, /if \(onQuestion && questionKey === key && sinceVoice >= TURN_END_AFTER_MS\)/);
});
