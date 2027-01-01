// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { VoiceCard } from "../src/features/audio/records/voice-cards.ts";
import {
  answerTo,
  speakerFor,
  waitingIn,
  withLine,
  withSpeaker,
} from "../src/features/audio/story/story-add.ts";
import { readStory } from "../src/features/audio/story/story-text.ts";

const voice = (name: string, line = "Female"): VoiceCard => ({
  id: name,
  name,
  line,
  tags: [],
  saved: null,
  option: name,
});
const cast = (text: string, added: string[] = []) => {
  const story = readStory(text, {}, added);
  return [...story.cast, ...waitingIn(story)].map(({ name }) => name);
};

test("a second voice turns plain text into a conversation", () => {
  const text = withSpeaker("what is going on\n\nand why", "Alba", "Charles");
  assert.equal(text, "Alba: what is going on\n\nAlba: and why\nCharles: ");
  assert.deepEqual(cast(text), ["Alba", "Charles"]);
  assert.equal(withSpeaker("", null, "Alba"), "Alba: ");
  assert.deepEqual(cast("Alba: "), ["Alba"]);
});

test("a voice added to a story speaks at once, and the story keeps its own voices", () => {
  const story = "It was dark.\n\n“Morning, Walter,” said Iris.\n\n“None,” said Walter.";
  const text = withSpeaker(story, null, "Mina");
  assert.equal(text, `${story}\n\nMina: `);
  assert.deepEqual(cast(text, ["Mina"]), ["Narrator", "Iris", "Walter", "Mina"]);
  assert.deepEqual(cast(`${text}Wait!`, ["Mina"]), ["Narrator", "Iris", "Walter", "Mina"]);
  assert.deepEqual(cast(`${text}Wait!`), ["Narrator", "Iris", "Walter"]);
});

test("a new speaker has the voice's name, or one that suits it", () => {
  assert.equal(speakerFor(voice("Alba"), []).name, "Alba");
  assert.equal(speakerFor(voice("macho female voice that went to war"), []).name, "Mina");
  assert.equal(speakerFor(voice("af_heart", "Male"), []).name, "Sam");
  const taken = readStory("Alba: hi\nMina: hello").cast;
  assert.equal(speakerFor(voice("Alba"), taken).name, "Nora");
  assert.equal(speakerFor(null, []).name, "Sam");
});

test("Enter at the end hands over to whoever spoke before", () => {
  const talk = "Sam: a\nMina: b\nLeo: c";
  assert.equal(answerTo(talk, talk.length), "\nMina: ");
  assert.equal(answerTo(talk, 6), null);
  assert.equal(answerTo("Sam: a", 6), null);
  assert.equal(answerTo("Sam: a\nMina: ", 13), null);
  assert.equal(answerTo("Once upon a time", 16), null);
});

test("a typed line takes the place of a name that waited for one", () => {
  assert.equal(withLine("Sam: a\nMina: ", "Mina: b"), "Sam: a\nMina: b");
  assert.equal(withLine("Sam: a\nMina: b", "Sam: c"), "Sam: a\nMina: b\nSam: c");
});
