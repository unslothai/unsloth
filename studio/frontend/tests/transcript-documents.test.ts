// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { strFromU8, unzipSync } from "fflate";
import { extractText, getDocumentProxy } from "unpdf";
import { transcriptFile } from "../src/features/audio/transcript-export.ts";
import { EMPTY_TRANSCRIPT_DETAILS } from "../src/features/audio/transcript-model.ts";
import { isEnglish, languageName, transcriptPage } from "../src/features/audio/transcript/transcript-document.ts";
import { writesAsText } from "../src/features/audio/transcript/pdf.ts";

const talk = {
  title: "Talking to a beekeeper.m4a",
  text: "How do you calm them? Slowly & surely – <never> “hurry”. And then?",
  model: "m",
  names: { A: "Priya" },
  details: {
    ...EMPTY_TRANSCRIPT_DETAILS,
    language: "en",
    duration: 860,
    speakers: [
      { id: "A", label: "Speaker 1" },
      { id: "B", label: "Speaker 2" },
    ],
    segments: [
      { start: 0, end: 2, text: "How do you calm them?", speaker: "A" },
      { start: 65, end: 70, text: "Slowly & surely – <never> “hurry”.", speaker: "B" },
      { start: 70, end: 71, text: "And then?", speaker: "A" },
    ],
  },
};

test("on paper a transcript has its title, its speakers and when they spoke", () => {
  assert.deepEqual(transcriptPage(talk), {
    title: "Talking to a beekeeper",
    about: "14:20 · English",
    blocks: [
      { name: "Priya", time: "0:00", text: "How do you calm them?" },
      { name: "Speaker 2", time: "1:05", text: "Slowly & surely – <never> “hurry”." },
      { name: "Priya", time: "1:10", text: "And then?" },
    ],
  });
});

test("a language reads the same by code or by name", () => {
  assert.deepEqual(["zh", "Chinese", "chinese", "yue", "pt-BR", null].map(languageName), [
    "Chinese",
    "Chinese",
    "Chinese",
    "Cantonese",
    "Brazilian Portuguese",
    "",
  ]);
  assert.deepEqual(["en", "en-US", "English", "english", "es", "Japanese", null].map(isEnglish), [
    true,
    true,
    true,
    true,
    false,
    false,
    false,
  ]);
});

test("the Word file is a zip of well-formed parts with every word escaped", async () => {
  const { content, mime } = await transcriptFile("docx", { ...talk, names: { A: "P\u0001 <b>" } });
  assert.match(mime, /wordprocessingml\.document$/);
  const files = unzipSync(content as Uint8Array);
  assert.deepEqual(Object.keys(files).sort(), [
    "[Content_Types].xml",
    "_rels/.rels",
    "word/_rels/document.xml.rels",
    "word/document.xml",
    "word/styles.xml",
  ]);
  const body = strFromU8(files["word/document.xml"]);
  assert.match(body, /Slowly &amp; surely – &lt;never&gt; “hurry”\./);
  assert.match(body, />P &lt;b&gt;</);
  const open = [...body.matchAll(/<(w:\w+)(?:\s[^>]*[^/])?>/g)].length;
  assert.equal(open, [...body.matchAll(/<\/w:\w+>/g)].length);
});

test("Arabic and Hebrew start from the right in Word", async () => {
  const segments = [{ start: 0, end: 2, text: "مرحبا بكم.", speaker: "A" }];
  const { content } = await transcriptFile("docx", { ...talk, details: { ...talk.details, segments } });
  const body = strFromU8(unzipSync(content as Uint8Array)["word/document.xml"]);
  assert.match(body, /<w:pStyle w:val="Normal"\/><w:bidi\/><\/w:pPr><w:r><w:rPr><w:rtl\/><\/w:rPr><w:t xml:space="preserve">مرحبا بكم\.</);
  assert.match(body, /<w:pStyle w:val="Title"\/><\/w:pPr>/);
});

test("the PDF holds real text, on as many pages as it needs", async () => {
  const { content, mime } = await transcriptFile("pdf", talk);
  assert.equal(mime, "application/pdf");
  const { text, totalPages } = await extractText(
    await getDocumentProxy(new Uint8Array(content as Uint8Array)),
    { mergePages: true },
  );
  assert.equal(totalPages, 1);
  assert.match(text, /Talking to a beekeeper/);
  assert.match(text, /Slowly & surely – <never> “hurry”\./);
  const long = await transcriptFile("pdf", {
    ...talk,
    text: Array.from({ length: 900 }, (_, i) => `Sentence number ${i}.`).join(" "),
    details: EMPTY_TRANSCRIPT_DETAILS,
  });
  const pages = await extractText(
    await getDocumentProxy(new Uint8Array(long.content as Uint8Array)),
    { mergePages: true },
  );
  assert.ok(pages.totalPages > 2);
  assert.match(pages.text, /number 0\.[\s\S]*number 899\./);
});

test("only Latin writing fits the PDF's built-in fonts", () => {
  const page = (text: string) => ({ title: "Café", about: "", blocks: [{ name: null, time: null, text }] });
  assert.equal(writesAsText(page("Déjà vu… 50 €")), true);
  for (const text of ["你好", "Привет", "नमस्ते", "مرحبا", "ok 👍"])
    assert.equal(writesAsText(page(text)), false, text);
});
