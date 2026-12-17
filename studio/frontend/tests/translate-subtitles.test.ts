// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  numberedBatch,
  parseSubtitles,
  rebuildSubtitles,
  segmentsToSrt,
  splitNumberedBatch,
  subtitleBatches,
  subtitleFileName,
  translateSubtitles,
} from "../src/features/translate/translate-subtitles.ts";

import { readSrc } from "./helpers/kit.ts";

const SRT = `1
00:00:01,000 --> 00:00:02,500
Hello there.

2
00:00:03,000 --> 00:00:05,000
- How are you?
- Fine.

3
00:00:06,000 --> 00:00:07,000
Goodbye.
`;

const VTT = `WEBVTT - Example
Kind: captions

NOTE a comment that is not a cue

intro
00:01.000 --> 00:02.000 align:start
<v Anna>Hello there.

00:00:03.000 --> 00:00:04.000
Goodbye.`;

const upper = (doc: NonNullable<ReturnType<typeof parseSubtitles>>) =>
  doc.cues.map((cue) => cue.text.toUpperCase());

test("an SRT file round trips exactly and keeps numbers and timings", () => {
  const doc = parseSubtitles(SRT);
  assert.ok(doc);
  assert.equal(doc.format, "srt");
  assert.deepEqual(
    doc.cues.map((cue) => cue.text),
    ["Hello there.", "- How are you?\n- Fine.", "Goodbye."],
  );
  assert.equal(rebuildSubtitles(doc, []), SRT);
  assert.equal(
    rebuildSubtitles(doc, upper(doc)),
    SRT.replace("Hello there.", "HELLO THERE.")
      .replace("- How are you?\n- Fine.", "- HOW ARE YOU?\n- FINE.")
      .replace("Goodbye.", "GOODBYE."),
  );
  assert.equal(
    rebuildSubtitles(doc, ["Hola."], 1),
    "1\n00:00:01,000 --> 00:00:02,500\nHola.",
  );
});

test("CRLF, a BOM and an SRT without cue numbers round trip", () => {
  const crlf = `\uFEFF${SRT.replaceAll("\n", "\r\n")}`;
  const doc = parseSubtitles(crlf);
  assert.ok(doc);
  assert.equal(rebuildSubtitles(doc, []), crlf);
  assert.equal(
    rebuildSubtitles(doc, ["A", "B\r\nC", "D"]).split("\r\n\r\n")[1],
    "2\r\n00:00:03,000 --> 00:00:05,000\r\nB\r\nC",
  );
  const bare =
    "00:00:01,000 --> 00:00:02,000\nHi\n\n00:00:03,000 --> 00:00:04,000\nBye";
  assert.equal(parseSubtitles(bare)?.cues.length, 2);
});

test("a WebVTT file keeps its header, notes, identifiers and cue settings", () => {
  const doc = parseSubtitles(VTT);
  assert.ok(doc);
  assert.equal(doc.format, "vtt");
  assert.deepEqual(
    doc.cues.map((cue) => cue.text),
    ["<v Anna>Hello there.", "Goodbye."],
  );
  assert.equal(rebuildSubtitles(doc, []), VTT);
  const out = rebuildSubtitles(doc, ["<v Anna>Hola.", "Adiós."]);
  assert.match(out, /^WEBVTT - Example\nKind: captions\n\nNOTE a comment/);
  assert.match(
    out,
    /intro\n00:01\.000 --> 00:02\.000 align:start\n<v Anna>Hola\./,
  );
});

test("WebVTT translation keeps the cues of CR, LF and CRLF files, and writes CR as LF", async () => {
  for (const eol of ["\r", "\n", "\r\n"]) {
    const source = [
      "WEBVTT",
      "",
      "intro",
      "00:01.000 --> 00:02.000 align:start",
      "Hello",
      "world",
      "",
      "00:03.000 --> 00:04.000",
      "Goodbye",
      "",
    ].join(eol);
    const written = eol === "\r" ? source.replaceAll("\r", "\n") : source;
    const doc = parseSubtitles(source);
    assert.ok(doc);
    assert.equal(doc.format, "vtt");
    assert.equal(rebuildSubtitles(doc, []), written);
    const output = await translateSubtitles(
      doc,
      async (prompt) => {
        assert.equal(prompt, "1. Hello\nworld\n2. Goodbye");
        return "1. Bonjour\nmonde\n2. Au revoir";
      },
      { signal: new AbortController().signal, onPhase() {}, onOutput() {} },
    );
    const newline = eol === "\r" ? "\n" : eol;
    assert.equal(
      output,
      written
        .replace(`Hello${newline}world`, `Bonjour${newline}monde`)
        .replace("Goodbye", "Au revoir"),
    );
  }
});

test("a stray CR before CRLF stays inside its SRT cue", () => {
  const source =
    "1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\r\nworld\r\n\r\n" +
    "2\r\n00:00:03,000 --> 00:00:04,000\r\nBye\r\n";
  const doc = parseSubtitles(source);
  assert.ok(doc);
  assert.equal(doc.cues.length, 2);
  assert.equal(rebuildSubtitles(doc, []), source);
});

test("plain text, prose with a timestamp and broken subtitles stay plain text", () => {
  for (const text of [
    "",
    "Hello world",
    "Meeting notes\n\nStarts 00:00:01,000 --> 00:00:02,000 sharp",
    "1\n00:00:01,000 --> 00:00:02,000\nHi\n\nA stray paragraph\n\n2\n00:00:03,000 --> 00:00:04,000\nBye",
    "WEBVTT\n\nno cues here",
  ]) {
    assert.equal(parseSubtitles(text), null, JSON.stringify(text));
  }
});

test("an SRT clipped inside its last block still parses and keeps the tail as is", () => {
  const clipped = `${SRT}\n4\n00:00:0`;
  const doc = parseSubtitles(clipped);
  assert.ok(doc);
  assert.equal(doc.cues.length, 3);
  assert.equal(rebuildSubtitles(doc, []), clipped);
});

test("batches hold consecutive cues with text within the passage size", () => {
  const texts = ["a".repeat(400), "", "b".repeat(400), "c".repeat(400), "d"];
  assert.deepEqual(subtitleBatches(texts, 1000), [
    [0, 2],
    [3, 4],
  ]);
  assert.deepEqual(subtitleBatches(["x".repeat(2000), "y"], 1000), [[0], [1]]);
});

test("a numbered reply splits back into its cues, or is refused", () => {
  assert.equal(
    numberedBatch(["Hello.", "- How are you?\n\n- Fine."]),
    "1. Hello.\n2. - How are you?\n- Fine.",
  );
  assert.deepEqual(
    splitNumberedBatch("1. Hola.\n\n2. - ¿Cómo estás?\n- Bien.", 2),
    ["Hola.", "- ¿Cómo estás?\n- Bien."],
  );
  assert.deepEqual(splitNumberedBatch("1、你好。\n2．再见。", 2), [
    "你好。",
    "再见。",
  ]);
  assert.equal(splitNumberedBatch("1. Hola. 2. Adiós.", 2), null);
  assert.equal(splitNumberedBatch("Hola.\nAdiós.", 2), null);
  assert.equal(splitNumberedBatch("1. Hola.\n3. Adiós.", 2), null);
  assert.equal(splitNumberedBatch("1. A\n2. B\n3. C", 2), null);
});

test("a batch the model merged is translated again cue by cue", async () => {
  const doc = parseSubtitles(SRT);
  assert.ok(doc);
  const sent: string[] = [];
  const outputs: string[] = [];
  const parts: string[] = [];
  const out = await translateSubtitles(
    doc,
    async (source) => {
      sent.push(source);
      // Merges the numbered batch into one line; single cues come back translated.
      return source.startsWith("1. ")
        ? "Hola. ¿Cómo estás? Bien. Adiós."
        : `ES ${source}`;
    },
    {
      signal: new AbortController().signal,
      onPhase: (phase) => parts.push(`${phase.part}/${phase.parts}`),
      onOutput: (output) => outputs.push(output),
    },
  );
  assert.equal(sent.length, 4);
  assert.deepEqual(sent.slice(1), [
    "Hello there.",
    "- How are you?\n- Fine.",
    "Goodbye.",
  ]);
  assert.deepEqual(parts, ["1/1"]);
  assert.equal(
    out,
    SRT.replace("Hello there.", "ES Hello there.")
      .replace("- How are you?", "ES - How are you?")
      .replace("Goodbye.", "ES Goodbye."),
  );
  assert.equal(outputs.at(-1), out);
});

test("an aligned batch is one request and keeps every timing", async () => {
  const doc = parseSubtitles(VTT);
  assert.ok(doc);
  let calls = 0;
  const out = await translateSubtitles(
    doc,
    async () => {
      calls += 1;
      return "1. <v Anna>Hola.\n2. Adiós.";
    },
    {
      signal: new AbortController().signal,
      onPhase: () => {},
      onOutput: () => {},
    },
  );
  assert.equal(calls, 1);
  assert.equal(
    out,
    VTT.replace("Hello there.", "Hola.").replace("Goodbye.", "Adiós."),
  );
});

test("the download is named after the opened file and the target language", () => {
  assert.equal(
    subtitleFileName("Movie.EN.srt", "fr", "srt"),
    "Movie.EN.fr.srt",
  );
  assert.equal(subtitleFileName("talk.vtt", "ja", "vtt"), "talk.ja.vtt");
  assert.equal(subtitleFileName(null, "de", "srt"), "subtitles.de.srt");
  assert.equal(subtitleFileName("Trip.MP4", "es", "srt"), "Trip.es.srt");
});

test("only text that parses as subtitles takes the cue path; other text is chunked as before", () => {
  const runner = readSrc("features/translate/translate-runner.ts");
  assert.match(
    runner,
    /const subtitles = parseSubtitles\(text\);[\s\S]*?let output = "";\s*if \(subtitles\) \{\s*output = await translateSubtitles\(\s*subtitles,/,
  );
  assert.match(
    runner,
    /\} else \{\s*const chunks = splitForTranslation\(text\);/,
  );
  const page = readSrc("features/translate/translate-page.tsx");
  // .srt and .vtt still open through the text reader, so the box shows the file as saved.
  assert.match(page, /const TEXT_FILE_EXTENSIONS =\s*"[^"]*\.srt,\.vtt,/);
  assert.match(page, /loadText\(text, file\.name\);/);
  const onPaste = page.match(/onPaste=\{\(event\) => \{([\s\S]*?)\n {18}\}\}/)?.[1] ?? "";
  assert.match(onPaste, /overflowingPaste\.current = true/);
  assert.doesNotMatch(
    onPaste,
    /preventDefault|loadText|setSource/,
    "a paste over the limit stays native: the draft is kept and undo works",
  );
  assert.match(
    page,
    /result && !stale && !busy && !result\.clipped && !clipped\s*\?\s*\(parseSubtitles\(output\)\?\.format \?\? null\)/,
  );
});

test("a numbered reply with a repeated or skipped marker is rejected", () => {
  assert.equal(splitNumberedBatch("1. a\n2. b\n2. c", 2), null);
  assert.equal(splitNumberedBatch("1. a\n3. b", 2), null);
  assert.deepEqual(splitNumberedBatch("1. a\nmore\n2. b", 2), ["a\nmore", "b"]);
});

test("cues whose own lines look numbered go one by one", async () => {
  const doc = parseSubtitles(
    "1\n00:00:01,000 --> 00:00:02,000\nShopping list:\n2. apples\n\n2\n00:00:03,000 --> 00:00:04,000\nBananas\n",
  );
  assert.ok(doc);
  const sent: string[] = [];
  const out = await translateSubtitles(
    doc,
    async (source) => {
      sent.push(source);
      return source.toUpperCase();
    },
    {
      signal: new AbortController().signal,
      onPhase: () => {},
      onOutput: () => {},
    },
  );
  assert.deepEqual(sent, ["Shopping list:\n2. apples", "Bananas"]);
  assert.match(
    out,
    /00:00:01,000 --> 00:00:02,000\nSHOPPING LIST:\n2\. APPLES/,
  );
  assert.match(out, /00:00:03,000 --> 00:00:04,000\nBANANAS/);
});

test("timed transcript segments become an SRT file the subtitle path reads", () => {
  const srt = segmentsToSrt([
    { start: 0, end: 1.5, text: " Hello there. " },
    { start: 1.5, end: 1.2, text: "General\n\nKenobi." },
    { start: 2, end: 3, text: "   " },
    { start: 3725.0004, end: 3727.9996, text: "Bye." },
  ]);
  assert.equal(
    srt,
    "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n" +
      "2\n00:00:01,500 --> 00:00:01,500\nGeneral\nKenobi.\n\n" +
      "3\n01:02:05,000 --> 01:02:08,000\nBye.\n",
  );
  const doc = parseSubtitles(srt ?? "");
  assert.ok(doc);
  assert.equal(doc.format, "srt");
  assert.deepEqual(
    doc.cues.map((cue) => cue.text),
    ["Hello there.", "General\nKenobi.", "Bye."],
  );
  assert.equal(segmentsToSrt([]), null);
  assert.equal(segmentsToSrt([{ start: 0, end: 1, text: " " }]), null);
});
