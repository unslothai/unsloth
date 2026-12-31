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

const go = async () => true;

test("a clip's shape finds its silences and survives silence itself", async () => {
  const rate = 1000;
  const samples = Float32Array.from({ length: 3000 }, (_, i) =>
    i >= 1000 && i < 1500 ? 0 : Math.sin(i),
  );
  const { seconds, pauses, fine } = (await soundFromSamples([samples], rate, go))!;
  assert.equal(seconds, 3);
  assert.equal(pauses.length, 1);
  assert.ok(
    Math.abs(pauses[0][0] - 1) < 0.03 && Math.abs(pauses[0][1] - 1.5) < 0.03,
  );
  assert.ok(fine.every((value) => value >= 0 && value <= 1));
  const silent = (await soundFromSamples([new Float32Array(500)], rate, go))!;
  assert.ok(silent.fine.every((value) => value === 0));
  assert.equal(soundFromPeaks([], null).fine.length, 0);
});

/** Sample by sample, as the wave was always read. */
function plainShape(channels: Float32Array[], rate: number) {
  const length = Math.max(0, ...channels.map((one) => one.length));
  const step = Math.max(1, Math.round(rate * 0.02));
  const power = new Float32Array(Math.max(1, Math.ceil(length / step)));
  const fine = new Float32Array(Math.min(3000, Math.max(60, length)));
  for (const channel of channels)
    for (let i = 0; i < channel.length; i += 1) {
      power[Math.floor(i / step)] += channel[i] * channel[i];
      const at = Math.min(fine.length - 1, Math.floor((i / length) * fine.length));
      fine[at] = Math.max(fine[at], Math.abs(channel[i]));
    }
  const top = Math.max(...fine);
  const level = power.map((sum) => Math.sqrt(sum / (step * Math.max(1, channels.length))));
  const quiet = Math.max(0.001, ([...level].sort((a, b) => a - b)[Math.floor(level.length * 0.9)] ?? 0) * 0.09);
  const pauses: [number, number][] = [];
  for (let i = 0, from = -1; i <= level.length; i += 1) {
    if (level[i] < quiet) from = from < 0 ? i : from;
    else if (from >= 0) {
      if ((i - from) * 0.02 >= 0.18) pauses.push([from * 0.02, Math.min(length / rate, i * 0.02)]);
      from = -1;
    }
  }
  return { seconds: length / rate, fine: fine.map((value) => (top < 0.001 ? 0 : value / top)), pauses };
}

test("a wave read in blocks has every bar and pause of one read sample by sample", async () => {
  let seed = 7;
  const noise = () => {
    seed = (seed * 48271) % 2147483647;
    return (seed / 2147483647) * 2 - 1;
  };
  const channel = (length: number) => {
    let loud = 1;
    return Float32Array.from({ length }, (_, i) => {
      if (i % 5003 === 0) loud = noise() < -0.4 ? 0 : Math.abs(noise());
      return noise() * loud;
    });
  };
  const lengths = [0, 1, 59, 60, 61, 2999, 3000, 3001, 7777, 22050, 66151, 999983, 1323001];
  for (const length of lengths)
    for (const [channels, rate] of [
      [[channel(length)], 22050],
      [[channel(length), channel(Math.floor(length * 0.7))], 44100],
      [[channel(length)], 20],
    ] as const)
      assert.deepEqual(await soundFromSamples(channels, rate, go), plainShape([...channels], rate), `${length} at ${rate}`);
});

test("a long clip lets the page draw while it is read, and stops when it is closed", async (t) => {
  let now = 0;
  t.mock.method(performance, "now", () => (now += 1));
  let rests = 0;
  const samples = new Float32Array(200_000).fill(0.5);
  await soundFromSamples([samples], 22050, async () => (rests += 1) > 0);
  assert.ok(rests > 100, String(rests));
  rests = 0;
  assert.equal(await soundFromSamples([samples], 22050, async () => (rests += 1) < 3), null);
  assert.equal(rests, 3);
});
