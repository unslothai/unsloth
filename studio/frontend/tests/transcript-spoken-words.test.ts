// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  type TranscriptContent,
  fixWord,
  spokenOf,
  tokensOf,
  turnsOf,
  wordAt,
} from "../src/features/audio/transcript/spoken-words.ts";

const seg = (start: number, end: number, text: string, speaker?: string) => ({
  start,
  end,
  text,
  ...(speaker && { speaker }),
});
const word = (start: number, end: number, text: string) => ({ start, end, word: text });
const read = (content: TranscriptContent, duration: number | null = 10) =>
  spokenOf(content.text, { ...content, duration });

const timed: TranscriptContent = {
  text: "Hello there, Bea. Is it raining?",
  segments: [seg(0, 2, "Hello there, Bea.", "S1"), seg(3, 5, "Is it raining?", "S2")],
  words: [
    word(0.1, 0.5, "Hello"),
    word(0.6, 0.9, "there"),
    word(1.2, 1.8, "bea"),
    word(3.1, 3.3, "Is"),
    word(3.4, 3.6, "it"),
    word(3.7, 4.6, "raining"),
  ],
};

test("the model's word times land on the written words, punctuation and all", () => {
  const spoken = read(timed);
  assert.equal(spoken.timing, "words");
  assert.deepEqual(
    spoken.words.map(({ text, start, line }) => [text, start, line]),
    [
      ["Hello", 0.1, 0],
      ["there,", 0.6, 0],
      ["Bea.", 1.2, 0],
      ["Is", 3.1, 1],
      ["it", 3.4, 1],
      ["raining?", 3.7, 1],
    ],
  );
  assert.deepEqual(
    [0, 0.05, 0.1, 0.55, 1.9, 2.9, 3.05, 4, 99].map((at) => wordAt(spoken, at)),
    [-1, -1, 0, 0, 2, 2, 2, 5, 5],
  );
});

test("a word the model did not time sits between its neighbours", () => {
  const { words } = read({ ...timed, words: timed.words.filter(({ word: w }) => w !== "there") });
  assert.deepEqual([words[1].start, words[1].end, words[1].own], [0.5, 1.2, null]);
  assert.equal(words[2].start, 1.2);
});

test("with line times only, words share the line by length", () => {
  const spoken = read({ ...timed, words: [] });
  assert.equal(spoken.timing, "lines");
  const [hello, there, bea, is] = spoken.words;
  assert.equal(hello.start, 0);
  assert.equal(bea.end, 2);
  assert.equal(is.start, 3);
  assert.ok(there.end - there.start > bea.end - bea.start);
  assert.equal(wordAt(spoken, 0.1), 0);
});

test("with no times at all, words follow the sound and skip its pauses", () => {
  const spoken = spokenOf("one two", { segments: [], words: [], duration: 10 }, [[4, 9]]);
  assert.equal(spoken.timing, "guess");
  assert.deepEqual(
    spoken.words.map(({ start, end }) => [start, end]),
    [
      [0, 2.5],
      [2.5, 10],
    ],
  );
  assert.equal(spokenOf("one", { segments: [], words: [], duration: null }).timing, "none");
});

test("Chinese and Thai are read word by word, without spaces between", () => {
  const tokens = tokensOf("你好，世界。 Hi");
  assert.equal(tokens.map(({ text }) => text).join(""), "你好，世界。Hi");
  assert.ok(tokens.length >= 3);
  assert.deepEqual([tokens[0].space, tokens[1].space, tokens.at(-1)?.space], [true, false, true]);
  assert.ok(tokens.every(({ text }) => /[\p{L}\p{N}]/u.test(text)));
  const { words } = read({
    text: "你好世界",
    segments: [seg(0, 4, "你好世界")],
    words: [word(0, 1, "你"), word(1, 2, "好"), word(2, 3, "世"), word(3, 4, "界")],
  });
  assert.equal(words[0].start, 0);
  assert.equal(words.at(-1)?.end, 4);
});

test("Chinese and Japanese sentences follow each other without a space", () => {
  const joined = (lines: string[], text = lines.join("")) => {
    const content = { text, segments: lines.map((line, i) => seg(i, i + 1, line, "S1")), words: [] };
    const { words } = read(content);
    return words.map(({ text: said, space }, i) => (i > 0 && space ? " " : "") + said).join("");
  };
  assert.equal(joined(["今天天气很好。", "我们去公园吧。"]), "今天天气很好。我们去公园吧。");
  assert.equal(joined(["そうですね。", "「はい」と言った。"]), "そうですね。「はい」と言った。");
  assert.equal(joined(["你好。", "Hello.", "你好。"]), "你好。 Hello. 你好。");
  assert.equal(joined(["네.", "안녕하세요."]), "네. 안녕하세요.");
  // The text and its lines split into other words here, so the text is made again from the lines.
  const content = { text: "不同的字。", segments: [seg(0, 1, "你好。"), seg(1, 2, "世界。")], words: [] };
  assert.equal(fixWord(content, read(content), 0, "您好。").text, "您好。世界。");
});

test("a new speaker, a long pause and a long read each start a paragraph", () => {
  assert.deepEqual(
    turnsOf(read(timed), false).map(({ speaker, from, to }) => [speaker, from, to]),
    [
      ["S1", 0, 3],
      ["S2", 3, 6],
    ],
  );
  const nine = "a b c d e f g h i.";
  const paused = { text: "", segments: [seg(0, 3, nine), seg(3.2, 5, nine), seg(9, 10, nine)], words: [] };
  assert.deepEqual(turnsOf(read(paused), false).map(({ from, to }) => [from, to]), [
    [0, 18],
    [18, 27],
  ]);
  const long = Array.from({ length: 30 }, () => "One two three four five.").join(" ");
  const parts = turnsOf(spokenOf(long, { segments: [], words: [], duration: null }), true);
  assert.deepEqual(parts.map(({ from, to }) => to - from), [60, 60, 30]);
});

test("fixing a word keeps every other time, and mends the line and the text", () => {
  const spoken = read(timed);
  const fixed = fixWord(timed, spoken, 2, "  Bea Arthur. ");
  assert.equal(fixed.text, "Hello there, Bea Arthur. Is it raining?");
  assert.equal(fixed.segments[0].text, "Hello there, Bea Arthur.");
  assert.equal(fixed.segments[1], timed.segments[1]);
  assert.deepEqual(
    fixed.words.filter((_, i) => i < 2 || i > 3),
    timed.words.filter((_, i) => i !== 2),
  );
  assert.deepEqual([fixed.words[2].start, fixed.words[3].end], [1.2, 1.8]);
  const again = read(fixed);
  assert.deepEqual(again.words.map(({ text }) => text).join(" "), fixed.text);
  assert.equal(again.words[4].start, 3.1);
  assert.equal(timed.words.length, 6);
});

test("an emptied word goes away, and the last one cannot", () => {
  const fixed = fixWord(timed, read(timed), 1, " ");
  assert.equal(fixed.text, "Hello Bea. Is it raining?");
  assert.equal(fixed.segments[0].text, "Hello Bea.");
  assert.equal(fixed.words.length, 5);
  const only = { text: "Yes", segments: [], words: [] };
  assert.equal(fixWord(only, read(only), 0, ""), only);
  assert.equal(fixWord(timed, read(timed), 0, "Hello"), timed);
});

test("a one-word line disappears with its word", () => {
  const content = {
    text: "Yes. Go on.",
    segments: [seg(0, 1, "Yes."), seg(1, 2, "Go on.")],
    words: [],
  };
  const fixed = fixWord(content, read(content), 0, "");
  assert.deepEqual([fixed.text, fixed.segments.length], ["Go on.", 1]);
});

test("plain text keeps its line breaks when a word is fixed", () => {
  const content = { text: "First line\n\nsecond lime", segments: [], words: [] };
  const spoken = read(content);
  assert.equal(turnsOf(spoken, true).length, 2);
  assert.equal(fixWord(content, spoken, 3, "line").text, "First line\n\nsecond line");
  assert.equal(fixWord(content, spoken, 0, "").text, "line\n\nsecond lime");
});
