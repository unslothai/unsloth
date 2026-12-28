// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  clipTitle,
  isLyrics,
  lyricLines,
} from "../src/features/audio/records/record-name.ts";
import {
  soundFromPeaks,
  soundFromSamples,
} from "../src/features/audio/records/sound-shape.ts";
import {
  timeWords,
  wordAt,
} from "../src/features/audio/records/word-timing.ts";

test("clips name themselves from their own words", () => {
  const rows: [string, string][] = [
    ["Mind the wet steps.", "Mind the wet steps"],
    [
      "Good evening, and welcome back. Tonight we talk to a beekeeper.",
      "Good evening, and welcome back",
    ],
    ["Speaker 1: [sigh] Not again.\nSpeaker 2: Yes.", "Not again"],
    [
      "The nine o'clock train is running twelve minutes late.",
      "The nine o'clock train is…",
    ],
    ["", ""],
    ["[laugh]", ""],
  ];
  for (const [text, title] of rows) assert.equal(clipTitle(text), title);
  const song =
    "[Verse]\nHang the lanterns low\n\n[Chorus]\nPaper lanterns, carry me";
  assert.equal(clipTitle(song, true), "Paper lanterns, carry me");
});

test("lyrics lose their tags; each section's first line keeps its name", () => {
  const song =
    "[Verse 1]\nHang the lanterns low\nLet the river learn\n\n[Chorus]\nCarry me";
  assert.equal(isLyrics(song), true);
  assert.equal(isLyrics("Oh no [sigh] not again"), false);
  assert.deepEqual(lyricLines(song), [
    { text: "Hang the lanterns low", section: "Verse 1" },
    { text: "Let the river learn", section: null },
    { text: "Carry me", section: "Chorus" },
  ]);
});

test("words follow the pauses really heard, in order and inside the clip", () => {
  const words = timeWords("Mind the step. The boat leaves now.", 4, [
    [0, 0.2],
    [1.4, 2],
    [3.8, 4],
  ]);
  assert.deepEqual(
    words.map(({ text }) => text).join(" "),
    "Mind the step. The boat leaves now.",
  );
  assert.equal(words[0].start, 0.2);
  assert.equal(words[2].end, 1.4);
  assert.equal(words[3].start, 2);
  assert.equal(words.at(-1)?.end, 3.8);
  for (let i = 1; i < words.length; i += 1)
    assert.ok(words[i].start >= words[i - 1].start);
  assert.equal(wordAt(words, 0), -1);
  assert.equal(wordAt(words, 2.01), 3);
  assert.equal(wordAt(words, 99), 6);
  assert.deepEqual(timeWords("", 4, []), []);
  assert.deepEqual(timeWords("Hello", 0, []), []);
});

test("a clip's shape finds its silences and survives silence itself", () => {
  const rate = 1000;
  const samples = Float32Array.from({ length: 3000 }, (_, i) =>
    i >= 1000 && i < 1500 ? 0 : Math.sin(i),
  );
  const { seconds, pauses, loud, fine } = soundFromSamples([samples], rate);
  assert.equal(seconds, 3);
  assert.equal(pauses.length, 1);
  assert.ok(
    Math.abs(pauses[0][0] - 1) < 0.03 && Math.abs(pauses[0][1] - 1.5) < 0.03,
  );
  for (const level of [loud, fine])
    assert.ok(level.every((value) => value >= 0 && value <= 1));
  const silent = soundFromSamples([new Float32Array(500)], rate);
  assert.ok(
    silent.loud.every((value) => value === 0) &&
      silent.fine.every((value) => value === 0),
  );
  assert.equal(soundFromPeaks([], null).loud.length, 900);
});
