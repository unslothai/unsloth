// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("a live STT session for another model is dropped before the recording fallback", () => {
  const src = readSrc("features/chat/adapters/studio-voice-loop-adapter.ts");
  const clip = src.slice(src.indexOf("const analyseClip"), src.indexOf("const early = createClipSpeculation"));
  const drop = clip.indexOf("live.pick !== pick");
  const fallback = clip.indexOf("transcribeAudioBlob(wav, { model: modelId, ggufVariant, signal: abort.signal })");
  assert.ok(drop > 0 && fallback > drop);
  assert.match(clip.slice(drop, fallback), /live\.session\.drop\(\);\s*live = null;/);
});
