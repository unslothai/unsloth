// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { keepVoiceHeard } from "../src/features/chat/voice/heard-cut.ts";
import {
  noteWrittenHeardCut,
  pendingHeardCut,
  setPendingHeardCut,
  writtenHeardMetadata,
} from "../src/features/chat/voice/voice-loop-bridge.ts";

const cut = { offset: 148, at: 1 };

test("an older copy keeps the cut the live reply carries", () => {
  const next = { stopReason: "stop", generationChunkCount: 597 };
  assert.deepEqual(keepVoiceHeard(next, { voiceHeard: cut, stopReason: "stop" }), { ...next, voiceHeard: cut });
});

test("no live cut (none taken, or the full reply restored) adds nothing", () => {
  const next = { stopReason: "stop" };
  assert.equal(keepVoiceHeard(next, {}), next);
  assert.equal(keepVoiceHeard(next, undefined), next);
});

test("the open reply's cut wins over the one an older copy carries", () => {
  const stale = { stopReason: "stop", voiceHeard: { offset: 300, at: 2 } };
  assert.deepEqual(keepVoiceHeard(stale, { voiceHeard: cut }), { stopReason: "stop", voiceHeard: cut });
  assert.equal(keepVoiceHeard({ voiceHeard: cut }, { voiceHeard: cut }).voiceHeard, cut);
});

test("a cut the user cleared with Use full reply is not written back from an older copy", () => {
  const stale = { stopReason: "stop", voiceHeard: cut };
  assert.deepEqual(keepVoiceHeard(stale, {}), { stopReason: "stop" });
  assert.equal(keepVoiceHeard(stale, undefined), stale);
});

test("with the thread off screen, the cut this session last wrote stands in for the open copy", () => {
  assert.equal(writtenHeardMetadata("r-offscreen"), undefined);
  noteWrittenHeardCut("r-offscreen", cut);
  assert.deepEqual(keepVoiceHeard({ stopReason: "stop" }, writtenHeardMetadata("r-offscreen")), { stopReason: "stop", voiceHeard: cut });
  noteWrittenHeardCut("r-offscreen", null);
  assert.deepEqual(keepVoiceHeard({ voiceHeard: cut }, writtenHeardMetadata("r-offscreen")), {});
});

test("only recent replies keep a written or pending cut", () => {
  noteWrittenHeardCut("r-old", cut);
  setPendingHeardCut("p-old", { offset: 1 });
  for (let i = 0; i < 100; i++) {
    noteWrittenHeardCut(`r-${i}`, cut);
    setPendingHeardCut(`p-${i}`, { offset: i });
  }
  assert.equal(writtenHeardMetadata("r-old"), undefined);
  assert.equal(pendingHeardCut("p-old"), null);
  assert.deepEqual(writtenHeardMetadata("r-99"), { voiceHeard: cut });
  assert.deepEqual(pendingHeardCut("p-99"), { offset: 99 });
});
