// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { VoiceCard } from "../src/features/audio/records/voice-cards.ts";
import { guessSeconds, spokenText, storyParts } from "../src/features/audio/story/story-lines.ts";
import { type Story, readStory } from "../src/features/audio/story/story-text.ts";

const partsOf = (story: Story) =>
  storyParts(story, new Map(story.cast.map(({ id, name }) => [id, { id, name } as VoiceCard])), "T").parts;
/** "Iris: Morning." for each line, as the voices get them. */
const spoken = (text: string, choices = {}, added: string[] = []) =>
  partsOf(readStory(text, choices, added)).flatMap(({ lines }) => lines.map((line) => `${line.speaker}: ${line.spoken}`));
const names = (text: string) => readStory(text).cast.map(({ name }) => name);

test("a speaker chosen for one No. stays with it", () => {
  const text = `"Will you go?" asked Tom.\n\n"No."\n\n"Pity," said Tom.`;
  const no = (from: string, choices: object) => spoken(from, choices).filter((line) => / No/.test(line));
  const { key } = readStory(text).chapters[0].paragraphs[1].spans[0];
  const above = `"Hungry?" asked Anna.\n\n"No," said Tom.\n\n${text}`;
  assert.deepEqual(no(above, { [key]: "Mina" }), ["Tom: No,", "Mina: No."]);
  // The line before it is edited.
  assert.deepEqual(no(text.replace("Will you go", "Are you going"), { [key]: "Mina" }), ["Mina: No."]);
  const second = readStory(above).chapters[0].paragraphs[3].spans[0].key;
  assert.deepEqual(no(above, { [second]: "Mina" }), ["Tom: No,", "Mina: No."]);
  // Its line goes; the other one is not its.
  assert.deepEqual(no(above.replace(`\n\n"No."`, ""), { [second]: "Mina" }), ["Tom: No,"]);
});

test("somebody added by hand says their own line, however the name is written", () => {
  const talk = "Tom: Hi.\nAnna: Hello.\n";
  assert.deepEqual(spoken(`${talk}Grandad joe: Rain today.`, {}, ["Grandad joe"]).slice(1), ["Anna: Hello.", "Grandad joe: Rain today."]);
  assert.deepEqual(spoken(`${talk}The old man: Rain today.`, {}, ["The old man"]).slice(1), ["Anna: Hello.", "The old man: Rain today."]);
});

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

test("only marks of the page are taken out of what is said", () => {
  const said = {
    "-5 degrees today.": "-5 degrees today.",
    "- one": "one",
    "Open my_long_name.txt.": "Open my_long_name.txt.",
    "2*3*4 is 24.": "2*3*4 is 24.",
    "<|prosody:speed_slow|> Hi. <|prosody:long_pause|> Bye.": "<|prosody:speed_slow|> Hi. <|prosody:long_pause|> Bye.",
    "He was *very* _odd_, **yes**.": "He was very odd, yes.",
    "他**很**累。": "他很累。",
    "** said Tom.": "said Tom.",
  };
  for (const [text, words] of Object.entries(said)) assert.equal(spokenText(text), words);
});

test("a title in bold above a script is not one of the people", () => {
  const show = "**Podcast: Cats**\n\n**Host 1:** Hello.\n\n**Host 2:** Hi.";
  assert.deepEqual(names(show), ["Narrator", "Host 1", "Host 2"]);
  assert.deepEqual(names(show.replace("**\n", "**  \n")), ["Narrator", "Host 1", "Host 2"]);
  assert.deepEqual(names("**Tom: Hi.**\n**Anna: Hello.**"), ["Tom", "Anna"]);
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

test("a line of Chinese is as long to say as a line of English", () => {
  const book = readStory("天黑了，路上没有人，风很大。".repeat(60));
  const lines = partsOf(book).flatMap((part) => part.lines);
  assert.equal(lines.map(({ spoken }) => spoken.replaceAll(" ", "")).join(""), "天黑了，路上没有人，风很大。".repeat(60));
  assert.ok(lines.every(({ spoken }) => spoken.length > 80 && spoken.length <= 160));
  // 660 characters and their marks: some two and a half minutes, not one.
  const seconds = guessSeconds(partsOf(book));
  assert.ok(seconds > 130 && seconds < 190, String(seconds));
});

test("a long book where nobody is named is read at once", () => {
  const book = Array.from({ length: 12000 }, (_, i) => (i % 2 ? `“第${i}行，今天很好。”小红说。` : "天黑了，路上没有人。")).join("\n\n");
  const started = performance.now();
  assert.equal(readStory(book).cast.length, 2);
  assert.ok(performance.now() - started < 2000);
});

test("a name that ends like a verb is still a name, and told speech is still told", () => {
  const cast = (text: string) => readStory(text).cast.map(({ name }) => name);
  assert.deepEqual(cast("弘道：こんにちは。\n花子：はい。\n弘道：行きましょう。\n花子：いいですね。"), ["弘道", "花子"]);
  assert.deepEqual(cast("贾似道：你好。\n小红：很好。\n贾似道：走吧。\n小红：好的。"), ["贾似道", "小红"]);
  assert.deepEqual(cast("ورد: مرحبا.\nسارة: أهلا.\nورد: هيا.\nسارة: حسنا."), ["ورد", "سارة"]);
  assert.ok(!cast("小明道：“你好。”\n小红道：“很好。”\n小明道：“走吧。”").some((name) => name.endsWith("道")));
});
