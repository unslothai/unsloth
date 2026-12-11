// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { turnCheck } from "../src/features/chat/voice/voice-mode-options.ts";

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
