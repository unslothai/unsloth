// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_VOICE_REPLY_INSTRUCTION,
  DEFAULT_VOICE_TURN_ENDING,
  VOICE_ROLLOUT_DEFAULTS,
} from "../src/features/chat/voice/voice-mode-options.ts";

test("there is one switch per latency phase", () => {
  assert.deepEqual(Object.keys(VOICE_ROLLOUT_DEFAULTS).sort(), [
    "clauseFirstChunk",
    "heardCut",
    "speechNormalize",
  ]);
});

test("the new choices default to Smart Turn and the conversation instruction", () => {
  assert.equal(DEFAULT_VOICE_TURN_ENDING, "smartTurn");
  assert.equal(DEFAULT_VOICE_REPLY_INSTRUCTION, "conversation");
});

test("Settings > Voice > Voice mode has a labelled switch for every setting", async () => {
  const { en } = await import("../src/i18n/locales/en.ts");
  for (const key of Object.keys(VOICE_ROLLOUT_DEFAULTS)) {
    const entry = (en.settings.voice.voiceMode.switches as Record<string, { label: string; description: string }>)[key];
    assert.ok(entry?.label && entry.description, key);
  }
  const mode = en.settings.voice.voiceMode;
  for (const option of ["smartTurn", "smartTurnJudge", "wait"] as const) {
    assert.ok(mode.turnEnding.options[option].label && mode.turnEnding.options[option].description, option);
  }
  for (const option of ["conversation", "spoken", "custom", "none"] as const) {
    assert.ok(mode.replyInstruction.options[option].label && mode.replyInstruction.options[option].description, option);
  }
});

test("the defaults: every switch on", () => {
  assert.deepEqual(VOICE_ROLLOUT_DEFAULTS, {
    clauseFirstChunk: true,
    speechNormalize: true,
    heardCut: true,
  });
});
