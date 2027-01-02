// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { VoiceCard } from "../src/features/audio/records/voice-cards.ts";
import { guessSeconds, lineKey, splitLong, spokenText, storyParts } from "../src/features/audio/story/story-lines.ts";
import { readStory } from "../src/features/audio/story/story-text.ts";
import { OWN_VOICE, castVoices, recordedCast, recordedVoices, voiceGender } from "../src/features/audio/story/story-voices.ts";
import { suggestSaying, wordPieces, wordSense } from "../src/features/audio/story/story-words.ts";

const ready = (name: string, ...tags: string[]): VoiceCard => ({ id: `made:${name}`, name, line: tags.join(", "), tags, saved: null, option: name });
const saved = (name: string, line = ""): VoiceCard => ({ id: name, name, line, tags: [], saved: { id: name } as VoiceCard["saved"], option: null });
const HEART = ready("Heart", "American English", "Female");
const BELLA = ready("Bella", "American English", "Female");
const ADAM = ready("Adam", "American English", "Male");
const DORA = ready("Dora", "Spanish", "Female");

const TEXT = `The Lamp\n\nIt was dark at Porthcawl.\n\n“Morning, Walter,” said Iris. “Any news?”\n\n“None,” said Walter.`;
const story = readStory(TEXT);
const given = (cast = castVoices(story.cast, [], [HEART, DORA, ADAM, BELLA], {}, "English")) =>
  Object.fromEntries([...cast.voices].map(([id, voice]) => [id, voice.name]));

test("everyone gets a voice of their own that fits and speaks the language", () => {
  assert.deepEqual(given(), { narrator: "Heart", iris: "Bella", walter: "Adam" });
  assert.equal(given(castVoices(story.cast, [], [HEART, DORA, ADAM, BELLA], {}, "Spanish")).narrator, "Dora");
  assert.deepEqual(["Female", "Male", "Warm"].map((tag) => voiceGender(ready("Nova", tag))), ["f", "m", null]);
});

test("a saved voice of the same name and a voice picked by hand come first", () => {
  assert.equal(given(castVoices(story.cast, [saved("walter")], [HEART, ADAM, BELLA], {}, null)).walter, "walter");
  assert.equal(given(castVoices(story.cast, [saved("walter")], [HEART, ADAM, BELLA], { walter: "made:Bella" }, null)).walter, "Bella");
  assert.equal(given(castVoices(story.cast, [], [HEART, ADAM, BELLA], { walter: "gone" }, null)).walter, "Adam");
});

test("too few voices are shared, and it says by whom", () => {
  const one = castVoices(story.cast, [], [], {}, null);
  assert.deepEqual(new Set([...one.voices.values()]), new Set([OWN_VOICE]));
  assert.deepEqual(one.sharing.map(({ name }) => name), ["Iris", "Walter"]);
  const two = castVoices(story.cast, [saved("Walter")], [], {}, null);
  assert.deepEqual(two.sharing.map(({ name }) => name), ["Iris"]);
  assert.equal(two.voices.get("iris"), OWN_VOICE);
});

test("everyone keeps the voice they had", () => {
  const kept = { narrator: "made:Heart", iris: "gran", walter: "made:Adam" };
  const cast = readStory(`“Hello,” said Ben.\n\n${TEXT}\n\n“Hi,” said Bella.`).cast;
  const all = [HEART, ADAM, BELLA, ready("Leo", "English", "Male"), ready("Nora", "English", "Female")];
  const now = given(castVoices(cast, [saved("gran")], all, {}, null, { ...kept, iris: "made:Bella" }));
  assert.deepEqual(now, { ben: "Leo", narrator: "Heart", iris: "Bella", walter: "Adam", bella: "Nora" });
  assert.deepEqual(given(castVoices(story.cast, [], [HEART, ADAM, BELLA], {}, null, kept)), { narrator: "Heart", iris: "Bella", walter: "Adam" });
  const few = castVoices(readStory("Ben: Hi.\nTom: Hi.\nLeo: Hi.").cast, [], [ADAM, HEART], {}, null, { tom: "made:Adam", leo: "made:Heart" });
  assert.deepEqual([given(few).tom, given(few).leo], ["Adam", "Heart"]);
});

test("each line goes to its own voice, with a pause that fits what follows", () => {
  const { kind, parts } = storyParts(story, castVoices(story.cast, [], [HEART, ADAM, BELLA], {}, null).voices, "The Lamp");
  assert.equal(kind, "story");
  assert.deepEqual(
    parts[0].lines.map(({ speaker, voice, spoken, gap }) => [speaker, voice.name, spoken, gap]),
    [
      ["Narrator", "Heart", "The Lamp", 0.9],
      ["Narrator", "Heart", "It was dark at Porthcawl.", 0.5],
      ["Iris", "Bella", "Morning, Walter,", 0.1],
      ["Narrator", "Heart", "said Iris.", 0.1],
      ["Iris", "Bella", "Any news?", 0.35],
      ["Walter", "Adam", "None,", 0.1],
      ["Narrator", "Heart", "said Walter.", 0.35],
    ],
  );
  assert.equal(parts[0].lines[2].text, "“Morning, Walter,”");
  assert.ok(guessSeconds(parts) > 5 && guessSeconds(parts) < 12);
});

test("one voice reads whole paragraphs", () => {
  const { kind, parts } = storyParts(story, castVoices(story.cast, [], [], {}, null).voices, "The Lamp");
  assert.equal(kind, "long");
  assert.deepEqual(parts[0].lines.map(({ spoken }) => spoken).at(-2), "Morning, Walter,” said Iris. “Any news?");
  assert.equal(storyParts(readStory("Iris: Hi\nWalter: Hello"), new Map([["iris", BELLA], ["walter", ADAM]]), "").kind, "talk");
});

test("a clip for each chapter that was chosen", () => {
  const book = readStory("# Kites\n\n## One\n\nIt rained.\n\n## Two\n\nIt stopped.\n\n## Three\n\nIt rained again.");
  const { parts } = storyParts(book, castVoices(book.cast, [], [HEART], {}, null).voices, "Kites", (at) => at !== 1);
  assert.deepEqual(parts.map(({ title }) => title), ["Kites, One", "Kites, Three"]);
  const long = readStory(Array.from({ length: 2100 }, (_, i) => `Line ${i} went by.`).join("\n\n"));
  const cut = storyParts(long, castVoices(long.cast, [], [HEART], {}, null).voices, "Long").parts;
  assert.deepEqual(cut.map(({ title, lines }) => [title, lines.length]), [["Long, part 1", 1000], ["Long, part 2", 1000], ["Long, part 3", 100]]);
});

test("long text is cut between sentences, never inside a word", () => {
  const text = "Mr. Walter came at 3.30 and he left again. ".repeat(40).trim();
  const cut = splitLong(text);
  assert.ok(cut.every((part) => part.length <= 400 && /^Mr\. .*again\.$/.test(part)));
  assert.equal(cut.join(" "), text);
  const run = "one two three four, ".repeat(60).trim();
  assert.ok(splitLong(run).every((part) => part.length <= 400));
  assert.equal(splitLong(run).join(" "), run);
  assert.deepEqual(splitLong("   "), []);
});

test("the voice gets the words without the marks", () => {
  assert.deepEqual(["“Morning,”", "— Hola —", "‘It’s the boys’ boat.’", "*Go* **now**", "'tis late", " said Iris. "].map(spokenText), [
    "Morning,",
    "Hola",
    "It’s the boys’ boat.",
    "Go now",
    "'tis late",
    "said Iris.",
  ]);
});

test("a line is made again only when its words, voice or saying change", () => {
  const line = { spoken: "At Porthcawl.", voice: HEART };
  const key = lineKey(line, "model", []);
  assert.equal(lineKey(line, "model", [{ word: "Tollan", say: "toll-an" }]), key);
  assert.notEqual(lineKey(line, "model", [{ word: "porthcawl", say: "porth-call" }]), key);
  assert.notEqual(lineKey({ ...line, voice: ADAM }, "model", []), key);
  assert.notEqual(lineKey(line, "other", []), key);
});

test("asks about names and measures, not about easy words", () => {
  const text =
    "Iris went to Porthcawl on Monday with Captain Finch and the RNLI. It was 12 km. The BBC came, and Llanelli's mayor. Something was wrong, and CHAPTER two was old.";
  const odd = (sayings: { word: string; say: string }[] = []) => wordPieces(text, wordSense(text), sayings).filter((piece) => piece.odd).map((piece) => piece.text);
  assert.deepEqual(odd(), ["Porthcawl", "RNLI", "12 km", "Llanelli"]);
  assert.deepEqual(odd([{ word: "porthcawl", say: "porth-call" }]), ["RNLI", "12 km", "Llanelli"]);
  assert.equal(wordPieces(text, wordSense(text), []).map((piece) => piece.text).join(""), text);
  assert.deepEqual(["Porthcawl", "RNLI", "12 km", "Tollan"].map(suggestSaying), ["porth-cawl", "R N L I", "12 kilometres", "tol-lan"]);
});

test("recorded voices prefer stable IDs and never infer saved voices from old labels", () => {
  const voices = recordedVoices([
    { speaker: "Narrator", voice: "Bella" },
    { speaker: "Narrator", voice: "Heart" },
    { speaker: "Iris", voice: "Heart", voice_id: "missing" },
    { speaker: "Walter", voice: "Heart" },
    { speaker: "Zoe", voice: "Gran" },
    { speaker: "Tom", voice: "Former name", voice_id: "Gran" },
    { speaker: "Sam", voice: "Bella" },
    { speaker: "Jo", voice: "Heart", voice_id: HEART.id },
  ], [saved("Heart"), saved("Gran")], [HEART, BELLA]);
  assert.deepEqual(Object.fromEntries(voices), {
    Narrator: null, Iris: null, Walter: null, Zoe: null, Tom: "Gran", Sam: BELLA.id, Jo: HEART.id,
  });
});

test("a chapter read alone keeps the voices its people had in the whole book", () => {
  const book = readStory("Chapter 1\n\n“Hello,” said Thomas Smith.\n\n“Cold,” said Mary Jones.\n\nChapter 2\n\n“Morning,” said Thomas.\n\n“Hi,” said Mary.");
  const voices = new Map(book.cast.map(({ id }, i) => [id, [HEART, BELLA, ready("Leo", "Male")][i]]));
  for (const { prompt, lines } of storyParts(book, voices, "Book").parts) {
    const recorded = recordedVoices(lines.map(({ speaker, voice }) => ({ speaker, voice_id: voice.id })), [], [...voices.values()]);
    const { cast } = readStory(`${prompt}\n\n“Yes,” said Zoe.`);
    assert.deepEqual(cast.map(({ id }) => recordedCast(cast, recorded)[id]), [...[...voices.values()].map(({ id }) => id), undefined]);
  }
});
