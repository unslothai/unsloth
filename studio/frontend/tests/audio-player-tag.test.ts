// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { cleanReplyText } from "../src/features/characters/prompt/display.ts";
import { textOf } from "../src/features/characters/prompt/round.ts";
import { spokenReply } from "../src/features/characters/voice.ts";
import { audioPlayerTag, replayTextWithoutClips } from "../src/features/chat/utils/audio-player-tag.ts";
import { markdownToSpeechText } from "../src/features/chat/utils/speech-text.ts";

const PLAYER = audioPlayerTag("UklGRg==");
const LEO = { name: "Leo" } as never;

test("the model reads a spoken reply back as its text", () => {
  assert.equal(replayTextWithoutClips(`Paris.\n${PLAYER}`), "Paris.");
  // Copied by a model from an older chat's history.
  assert.equal(replayTextWithoutClips('Paris.\n\n<audio-player src="[audio]" />'), "Paris.");
  assert.equal(replayTextWithoutClips("clip: data:audio/mp3;base64,QUJD"), "clip: [audio]");
  assert.equal(replayTextWithoutClips(""), "");
});

test("a turn that was only a clip is not emptied, which would drop it from the history", () => {
  assert.equal(replayTextWithoutClips(PLAYER), "[audio]");
});

test("the player is not read aloud, put in a character's prompt or cut by the trim setting", () => {
  assert.equal(markdownToSpeechText(`Paris.\n\n${PLAYER}`), "Paris.");
  assert.equal(spokenReply(`Leo: "Paris."\n\n${PLAYER}`, LEO, "dialogue"), "Paris.");
  assert.equal(textOf({ content: [{ type: "text", text: "Paris." }, { type: "text", text: PLAYER }] }), "Paris.");
  assert.equal(cleanReplyText(PLAYER, { trimIncomplete: true }), PLAYER);
  assert.equal(cleanReplyText("Done. And th", { trimIncomplete: true }), "Done.");
});
