// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { pcmWavBase64 } from "../src/features/chat/utils/wav-chunks.ts";
import {
  type FirstSend,
  birthKeepsTurn,
  foldIntoFirstSend,
  noteBirthSend,
} from "../src/features/chat/voice/first-send.ts";

const read = (path: string) => readFileSync(new URL(path, import.meta.url), "utf8");
const clip = (n: number) => pcmWavBase64(new Float32Array(n).fill(0.1), 16000);
const dataBytes = (wav: string) => Buffer.from(wav, "base64").readUInt32LE(40);

test("a fragment heard while the first message attaches joins its text and clip", () => {
  const pending: FirstSend = { text: "Set a reminder.", audio: clip(100), turn: 3, threadId: null };
  const now = { turn: 3, threadId: null, messages: 0 };
  assert.equal(
    foldIntoFirstSend(pending, "for my dentist appointment tomorrow at nine", clip(50), now),
    true,
  );
  assert.equal(pending.text, "Set a reminder. for my dentist appointment tomorrow at nine");
  assert.equal(dataBytes(pending.audio ?? ""), (100 + 50) * 2);
});

test("a fragment without a clip sends the joined text with no audio", () => {
  const pending: FirstSend = { text: "Set a reminder.", audio: clip(100), turn: 1, threadId: null };
  assert.equal(foldIntoFirstSend(pending, "tomorrow", null, { turn: 1, threadId: null, messages: 0 }), true);
  assert.equal(pending.text, "Set a reminder. tomorrow");
  assert.equal(pending.audio, null);
});

test("nothing folds once the message landed, the turn reset or the chat changed", () => {
  const make = (): FirstSend => ({ text: "a", audio: null, turn: 1, threadId: null });
  assert.equal(foldIntoFirstSend(null, "b", null, { turn: 1, threadId: null, messages: 0 }), false);
  assert.equal(foldIntoFirstSend(make(), "b", null, { turn: 1, threadId: null, messages: 1 }), false);
  assert.equal(foldIntoFirstSend(make(), "b", null, { turn: 2, threadId: null, messages: 0 }), false);
  assert.equal(foldIntoFirstSend(make(), "b", null, { turn: 1, threadId: "t1", messages: 0 }), false);
});

test("voice's own first send keeps the turn still being said through the thread's birth", () => {
  assert.equal(birthKeepsTurn(1_000_000), false);
  noteBirthSend(1_000_000);
  assert.equal(birthKeepsTurn(1_000_500), true);
  assert.equal(birthKeepsTurn(1_020_000), false);
});

test("the birth and the engine remount clear a held turn only outside a voice first send", () => {
  const page = read("../src/features/chat/chat-page.tsx");
  assert.match(page, /getVoiceMode\(\) !== "off" && !birthKeepsTurn\(\)\) clearHeldTurn\(\)/);
  const engine = read("../src/features/chat/voice/voice-engine.tsx");
  assert.match(engine, /if \(!birthKeepsTurn\(\)\) clearHeldTurn\(\);/);
  assert.match(engine, /foldIntoFirstSend\(firstSendRef\.current, text, turnAudio,/);
  assert.match(engine, /if \(threadId === null\) noteBirthSend\(\);/);
});
