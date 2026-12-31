// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { VoiceCard } from "../src/features/audio/records/voice-cards.ts";
import { storyParts } from "../src/features/audio/story/story-lines.ts";
import { type Story, readStory } from "../src/features/audio/story/story-text.ts";

const partsOf = (story: Story) =>
  storyParts(story, new Map(story.cast.map(({ id, name }) => [id, { id, name } as VoiceCard])), "T").parts;
const spoken = (text: string, choices = {}, added: string[] = []) =>
  partsOf(readStory(text, choices, added)).flatMap(({ lines }) => lines.map((line) => `${line.speaker}: ${line.spoken}`));
const names = (text: string) => readStory(text).cast.map(({ name }) => name);

test("a stage direction on a line of its own is shown, not said", () => {
  const text = "TOM: Hello.\n(He sits down.)\n[Beat]\nHow are you?\nANNA: Fine.\n[Door slams.]\nTOM: Who is there?";
  assert.deepEqual(spoken(text), ["Tom: Hello.", "Tom: How are you?", "Anna: Fine.", "Tom: Who is there?"]);
  assert.ok(readStory(text).chapters[0].paragraphs.some(({ spans }) => spans[0].text === "(He sits down.)"));
});

test("a quote over several paragraphs is one person's, at the start of a scene too", () => {
  const text = "“I went out.\n\n“It was cold.\n\n“Then I came back,” said Tom.\n\n“Good,” said Anna.";
  assert.deepEqual(
    spoken(text).filter((line) => !line.startsWith("Narrator")),
    ["Tom: I went out.", "Tom: It was cold.", "Tom: Then I came back,", "Anna: Good,"],
  );
});

test("the text saved with a clip has the same people in it when it is used again", () => {
  const same = (text: string, clips: number) => {
    const parts = partsOf(readStory(text));
    assert.equal(parts.length, clips);
    for (const { prompt } of parts) assert.deepEqual(names(prompt).sort(), names(text).sort());
    if (clips === 1) assert.deepEqual(spoken(parts[0].prompt), spoken(text));
  };
  same("TOM\nHello there.\n\nANNA (quietly)\nHi, Tom.\n\nTOM\nBye.", 1);
  same("TOM: Hello.\n(He sits.)\nAre you well?\n\nANNA: Fine.", 1);
  same(Array.from({ length: 1200 }, (_, i) => `${i % 2 ? "Mina" : "Sam"}: Line ${i}.`).join("\n"), 2);
  same(Array.from({ length: 700 }, (_, i) => `“Line ${i} here,” said ${i % 2 ? "Mina" : "Sam"}. “And more.”`).join("\n\n"), 3);
});

test("a script in a writing without capitals has its people too", () => {
  assert.deepEqual(spoken("小明：你好，今天怎么样？\n小红：很好，谢谢。\n小明：再见。"), ["小明: 你好，今天怎么样？", "小红: 很好，谢谢。", "小明: 再见。"]);
  assert.deepEqual(names("田中：「おはよう」\n鈴木：「おはようございます」"), ["田中", "鈴木"]);
  assert.deepEqual(names("小明:你好\n小红:很好\n小明:再见"), ["小明", "小红"]);
  assert.deepEqual(names("철수: 안녕하세요\n영희: 네\n철수: 갑시다"), ["철수", "영희"]);
  assert.deepEqual(names("أحمد: مرحبا\nفاطمة: شكرا\nأحمد: وداعا"), ["أحمد", "فاطمة"]);
  assert.deepEqual(names("وليد: مرحبا\nفاطمة: شكرا\nوليد: وداعا"), ["وليد", "فاطمة"]);
  assert.deepEqual(names("דני: שלום\nרותי: מה שלומך\nדני: טוב"), ["דני", "רותי"]);
  assert.deepEqual(names("राम: नमस्ते\nसीता: कैसे हो\nराम: ठीक हूँ"), ["राम", "सीता"]);
  assert.deepEqual(names("旁白：天黑了。\n小明：走吧。\n旁白：他们走了。"), ["Narrator", "小明"]);
  assert.deepEqual(names("Q：什么？\nA：猫。"), ["Q", "A"]);
});

test("notes and prose in those writings are not people", () => {
  for (const text of [
    "注意：明天下雨。\n时间：10:35\n地点：北京\n备注：带伞。",
    "メモ：明日\n参考：本\n例：猫",
    "小明说：今天去吧。\n\n小红问：去哪里？\n\n小明说：去公园。",
    "قال أحمد: مرحبا\n\nقالت فاطمة: شكرا\n\nقال أحمد: وداعا",
    "دخل أحمد.\n\nوقال أحمد: مرحبا.\n\nفقالت فاطمة: أهلا.\n\nوقال أحمد: كيف حالك؟",
    "דני נכנס.\n\nואמר דני: שלום.\n\nוענתה רותי: היי.\n\nואמר דני: מה שלומך?",
    "小明想：今天去吧。\n\n小红想：去哪里？\n\n小明想：去公园。",
    "第一章：开始\n\n天黑了。\n\n第二章：结束\n\n天亮了。",
    "राम ने कहा: नमस्ते\n\nसीता ने पूछा: कैसे हो",
  ])
    assert.equal(readStory(text).script, false, text);
});

test("what is said in 「」 and in Chinese quotes is not the narrator's", () => {
  const quoted = (text: string) => spoken(text).filter((line) => !line.startsWith("Narrator")).map((line) => line.replace(/^.*?: /, ""));
  assert.deepEqual(quoted("「おはよう」と田中さんは言った。\n\n『吾輩は猫である』は小説だ。「愛」という言葉。"), ["おはよう"]);
  assert.deepEqual(quoted("“你好，”小明说。“今天怎么样？”\n\n小红说：“很好”。"), ["你好，", "今天怎么样？", "很好"]);
  assert.deepEqual(quoted("قال أحمد: «مرحبا، كيف حالك؟»"), ["مرحبا، كيف حالك؟"]);
});

test("a name that ends like a verb is still a name, and told speech is still told", () => {
  const cast = (text: string) => readStory(text).cast.map(({ name }) => name);
  assert.deepEqual(cast("弘道：こんにちは。\n花子：はい。\n弘道：行きましょう。\n花子：いいですね。"), ["弘道", "花子"]);
  assert.deepEqual(cast("贾似道：你好。\n小红：很好。\n贾似道：走吧。\n小红：好的。"), ["贾似道", "小红"]);
  assert.deepEqual(cast("ورد: مرحبا.\nسارة: أهلا.\nورد: هيا.\nسارة: حسنا."), ["ورد", "سارة"]);
  assert.ok(!cast("小明道：“你好。”\n小红道：“很好。”\n小明道：“走吧。”").some((name) => name.endsWith("道")));
});

test("the saved label follows a speaker correction without changing the words or directions", () => {
  for (const name of ["Walter", "Narrator"]) {
    const source = "Iris: Hello.\nWalter: Thanks.\nIris： (quietly) Tell Iris the news.";
    const key = readStory(source).chapters[0].paragraphs.at(-1)!.spans.at(-1)!.key;
    const choices = { [key]: name };
    const [{ prompt }] = partsOf(readStory(source, choices));
    assert.equal(prompt, `Iris: Hello.\n\nWalter: Thanks.\n\n${name}： (quietly) Tell Iris the news.`);
    assert.deepEqual(spoken(prompt), spoken(source, choices));
    assert.ok(partsOf(readStory(source))[0].prompt.endsWith("Iris： (quietly) Tell Iris the news."));
  }
});

test("a corrected cue is still read as a cue in every way a script can write one", () => {
  for (const source of [
    "IRIS. Hello.\nWALTER. Thanks.\nIRIS. Bye.\nWALTER. Later.",
    "IRIS (quietly). Hello.\nWALTER. Thanks.\nIRIS. Bye.\nWALTER. Later.",
    "IRIS\nHello.\n\nWALTER\nThanks.\n\nIRIS\nBye.\n\nWALTER\nLater.",
    "**Iris:** Hello.\n**Walter:** Thanks.\n**Iris:** Bye.\n**Walter:** Later.",
    "小明:你好。\n小红:很好。\n小明:走吧。\n小红:好的。",
    "小明：你好。\n小红：很好。\n小明：走吧。\n小红：好的。",
  ]) {
    const { chapters } = readStory(source);
    const { key } = chapters[0].paragraphs[0].spans.find(({ said }) => said)!;
    for (const name of ["Walter", "Narrator"]) {
      const choices = { [key]: name };
      const [{ prompt }] = partsOf(readStory(source, choices));
      assert.deepEqual(spoken(prompt), spoken(source, choices), prompt);
    }
  }
});

test("a typed name without capitals is still written as a cue", () => {
  const source = "Iris: Hello.\nWalter: Thanks.\nIris: Bye.\nWalter: Later.";
  const { key } = readStory(source).chapters[0].paragraphs[0].spans.find(({ said }) => said)!;
  const [{ prompt }] = partsOf(readStory(source, { [key]: "Alice smith" }));
  assert.equal(spoken(prompt)[0], "Alice Smith: Hello.");
  const [{ prompt: kept }] = partsOf(readStory(source, { [key]: "Ludwig van Beethoven" }));
  assert.equal(spoken(kept)[0], "Ludwig van Beethoven: Hello.");
});

test("a stage direction does not carry a speaker correction into the next line", () => {
  const source = "Iris: Hello.\n(He sits.)\nAre you well?\nWalter: Fine.\nIris: Good.";
  const said = readStory(source).chapters[0].paragraphs.flatMap((p) => p.spans.filter((s) => s.said));
  for (const { key } of said.slice(0, 2)) {
    const choices = { [key]: "Walter" };
    const [{ prompt }] = partsOf(readStory(source, choices));
    assert.deepEqual(spoken(prompt), spoken(source, choices));
  }
});

test("the corrected label survives splitting a long script into parts", () => {
  const source = Array.from({ length: 1200 }, (_, i) => `${i % 2 ? "Mina" : "Sam"}: Line ${i}.`).join("\n");
  const key = readStory(source).chapters[0].paragraphs.at(-1)!.spans.at(-1)!.key;
  const choices = { [key]: "Sam" };
  const parts = partsOf(readStory(source, choices));
  assert.equal(parts.length, 2);
  assert.deepEqual(parts.flatMap(({ prompt }) => spoken(prompt)), spoken(source, choices));
});
