// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import type * as Runner from "../src/features/translate/translate-runner.ts";
import * as detect from "../src/features/translate/detect-language.ts";
import * as names from "../src/features/translate/translate-names.ts";
import * as overlap from "../src/features/translate/translate-overlap.ts";
import * as subtitles from "../src/features/translate/translate-subtitles.ts";
import * as text from "../src/features/translate/translate-text.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { annotateNames, findNames, nameSpelling } = names;

test("names are runs of capitalised words, not a capital opening a sentence", () => {
  assert.deepEqual(
    findNames("Survivor contestant Devin Way was voted out on day 12."),
    ["Devin Way"],
  );
  assert.deepEqual(
    findNames("Yesterday, Siobhan Kowalczyk met Jürgen Klopp in Liverpool."),
    ["Siobhan Kowalczyk", "Jürgen Klopp", "Liverpool"],
  );
  assert.deepEqual(findNames("I'm fine. The cat sat.\nWe left."), []);
  assert.deepEqual(
    findNames("Send it to Marcus Oyelaran before Friday in May."),
    ["Marcus Oyelaran"],
  );
  assert.deepEqual(findNames("Jean-Luc Picard met Picard."), [
    "Jean-Luc Picard",
    "Picard",
  ]);
});

test("subtitle markup and line openers are not names; pasted angle brackets are text", () => {
  assert.deepEqual(findNames("<i>Hello there.</i>"), []);
  assert.deepEqual(findNames("- Hello there.\n— Thanks, Paul."), ["Paul"]);
  assert.deepEqual(findNames("1. - Hello there.\n2. –Hi"), []);
  assert.deepEqual(findNames("I saw Paul - Mary too."), ["Paul", "Mary"]);
  assert.deepEqual(findNames("1. <i>Hello there.</i>\n2. Hi"), []);
  assert.deepEqual(
    findNames(
      "♪ Hello ♪\n[door slams] What?\n(laughs) Hello.\n>> Thanks.\n{\\an8}Yes, Paul.",
    ),
    ["Paul"],
  );
  assert.deepEqual(findNames("<Alice> hi, Bob."), ["Alice", "Bob"]);
  assert.deepEqual(findNames("If x<b and John>c, Mary wins."), [
    "John",
    "Mary",
  ]);
  assert.deepEqual(findNames("if (a<i && Alice>0) return;"), ["Alice"]);
  assert.deepEqual(findNames("He wrote <I love Paris> on the wall."), [
    "Paris",
  ]);
  assert.deepEqual(
    findNames("If x<v then\n2. We met Devin Way.\n3. >> Next."),
    ["Devin Way"],
  );
  assert.deepEqual(
    findNames(
      "<v Anna> Hello.\n<I>Hi</I>, <FONT face='Times New Roman'>Paul</FONT>.",
    ),
    ["Paul"],
  );
  assert.deepEqual(
    findNames("<v Devin Way>Survivor contestant <b>Devin Way</b> left."),
    ["Devin Way"],
  );
});

test("a long divider line does not make name finding backtrack", () => {
  assert.deepEqual(findNames(`Intro.\n${"-".repeat(40)}\nI met Alice.`), [
    "Alice",
  ]);
});

test("a standalone name translation is kept only when it is a different spelling", () => {
  assert.equal(nameSpelling("Devin Way", " डेविन वे।\n"), "डेविन वे");
  assert.equal(nameSpelling("Devin Way", "Devin Way"), null);
  assert.equal(nameSpelling("Devin Way", "डेविन\nवे"), null);
  assert.equal(nameSpelling("Way", "यह एक बहुत लंबा उत्तर है जो नाम नहीं है"), null);
});

test("the original goes after the first mention only, and never twice", () => {
  const spelled = [{ source: "Devin Way", target: "डेविन वे" }];
  const done = new Set<string>();
  const once = annotateNames("डेविन वे जीते। डेविन वे खुश हैं।", spelled, done);
  assert.equal(once, "डेविन वे (Devin Way) जीते। डेविन वे खुश हैं।");
  assert.equal(
    annotateNames("डेविन वे फिर आए।", spelled, done),
    "डेविन वे फिर आए।",
  );
  assert.equal(annotateNames(once, spelled, new Set()), once);
});

test("a surname alone is matched to its own mention, never inside the full name", () => {
  const spelled = [
    { source: "Picard", target: "Пикар" },
    { source: "Jean-Luc Picard", target: "Жан-Люк Пикар" },
  ];
  assert.equal(
    annotateNames(
      "Жан-Люк Пикар встретил Пикар. Жан-Люк Пикар ушёл.",
      spelled,
      new Set(),
    ),
    "Жан-Люк Пикар (Jean-Luc Picard) встретил Пикар (Picard). Жан-Люк Пикар ушёл.",
  );
  assert.equal(
    annotateNames("Жан-Люк Пикар ушёл.", spelled, new Set()),
    "Жан-Люк Пикар (Jean-Luc Picard) ушёл.",
  );
});

test("two names with one spelling are both left alone rather than guessed", () => {
  const spelled = [
    { source: "Sean", target: "Шоном" },
    { source: "Shawn", target: "Шоном" },
    { source: "Moscow", target: "Москве" },
  ];
  assert.equal(
    annotateNames("Я поговорил с Шоном и Шоном в Москве.", spelled, new Set()),
    "Я поговорил с Шоном и Шоном в Москве (Moscow).",
  );
});

test("a shared full-name spelling still keeps its surname out of it", () => {
  const spelled = [
    { source: "John Smith", target: "Джон Смит" },
    { source: "Jon Smith", target: "Джон Смит" },
    { source: "Smith", target: "Смит" },
  ];
  assert.equal(
    annotateNames("Джон Смит встретил Джон Смит и Смит.", spelled, new Set()),
    "Джон Смит встретил Джон Смит и Смит (Smith).",
  );
});

test("a spelling ending another word is not that name", () => {
  const mali = [{ source: "Mali", target: "马里" }];
  assert.equal(
    annotateNames("我住在索马里，而不是马里。", mali, new Set()),
    "我住在索马里，而不是马里。",
  );
  const li = [{ source: "Li", target: "ली" }];
  assert.equal(
    annotateNames("मैंने कली देखी। ली आए।", li, new Set()),
    "मैंने कली देखी। ली (Li) आए।",
  );
});

test("a spelling inside a longer word is skipped, an attached prefix is not", () => {
  const klopp = [{ source: "Jürgen Klopp", target: "يورغن كلوب" }];
  assert.equal(
    annotateNames("التقت بيورغن كلوب أمس", klopp, new Set()),
    "التقت بيورغن كلوب (Jürgen Klopp) أمس",
  );
  assert.equal(
    annotateNames("رأيت يورغن كلوبه", klopp, new Set()),
    "رأيت يورغن كلوبه",
  );
  const toronto = [{ source: "Toronto", target: "ቶሮንቶ" }];
  assert.equal(
    annotateNames("ከቶሮንቶ ተቀላቀለች።", toronto, new Set()),
    "ከቶሮንቶ (Toronto) ተቀላቀለች።",
  );
});

const GLOSSED = "सर्वाइवर प्रतियोगी डेविन वे को 12वें दिन बाहर कर दिया गया।";
const UNGLOSSED = "सर्वाइवर प्रतियोगी डेविन वई को 12वें दिन बाहर कर दिया गया।";

function fakeModel(sent: string[]) {
  return async function* (request: { messages: { content: string }[] }) {
    const content = request.messages[0].content;
    sent.push(content);
    const passage = content.includes("Devin Way as डेविन वे")
      ? GLOSSED
      : UNGLOSSED;
    const reply = content.includes("<source>\nDevin Way\n</source>")
      ? "डेविन वे"
      : content.includes("<source>\n1. The floor")
        ? `1. डेविन वे गीला है।\n2. ${passage}`
        : content.includes("<source>\n1. ")
          ? `1. ${passage}\n2. ${passage}`
          : passage;
    yield { choices: [{ delta: { content: reply }, finish_reason: "stop" }] };
  };
}

function loadRunner(sent: string[]) {
  const generalMessages = text.generalMessages;
  return loadWithStubs<typeof Runner>(
    new URL("../src/features/translate/translate-runner.ts", import.meta.url),
    {
      "@/features/chat/api/chat-api": {
        streamChatCompletions: fakeModel(sent),
      },
      "@/features/chat/external-providers": {
        isExternalModelId: () => true,
        parseExternalModelId: () => null,
      },
      "@/features/chat/stores/chat-runtime-store": {},
      "@/features/chat/utils/chat-title": {
        buildShortRequest: async (model: string) => ({
          model,
          messages: [],
          stream: true,
        }),
        resolveExternalRouting: () => ({ kind: "local" }),
      },
      "@/features/hf-auth": {},
      "@/features/hub/download-manager/constants": {},
      "@/features/hub/download-manager/download-manager-controller": {},
      "@/features/hub/lib/model-identity": {},
      "@/features/hub/stores/hf-token-store": {},
      "@/lib/navigation-nonce": {},
      "@/lib/translation-models": { isTranslationOnlyRepo: () => false },
      "./detect-language": detect,
      "./models": {
        CUSTOM_TRANSLATE_MODEL: "custom",
        dedicatedTranslateModel: () => null,
        translateModelSampling: () => null,
        translatePromptModel: () => "custom",
        translateMessages: (
          _id: string,
          source: string,
          options: text.TranslatePromptOptions,
        ) => generalMessages(source, options),
      },
      "./quant-on-disk": {},
      "./translate-names": names,
      "./translate-overlap": overlap,
      "./translate-subtitles": subtitles,
      "./translate-text": text,
    },
  );
}

async function run(
  source: string,
  keepNames: boolean,
  sourceCode: string | null = null,
) {
  const sent: string[] = [];
  const prompt = {
    sourceName: null,
    targetName: "Hindi",
    mode: "automatic" as const,
    tone: "default" as const,
    keepNames,
    sourceCode,
  };
  const { output } = await loadRunner(sent).runTranslation({
    text: source,
    prompt,
    modelId: "custom" as never,
    custom: { id: "external::p::m", name: "m" } as never,
    signal: new AbortController().signal,
    onPhase: () => {},
    onOutput: () => {},
  });
  return { output, sent, prompt };
}

const PROMPT = {
  sourceName: null,
  targetName: "Hindi",
  mode: "automatic" as const,
  tone: "default" as const,
};
const SPELLED = [{ source: "Devin Way", target: "डेविन वे" }];
const SOURCE = "Survivor contestant Devin Way was voted out on day 12.";

test("off: one request, byte-identical to the prompt without the option", async () => {
  const { output, sent, prompt } = await run(SOURCE, false);
  assert.equal(output, UNGLOSSED);
  assert.deepEqual(sent, [
    text.generalMessages(SOURCE, { ...prompt, keepNames: undefined })[0]
      .content,
  ]);
});

test("on: the name is spelled first, given as a reference, and its original added", async () => {
  const { output, sent } = await run(SOURCE, true);
  assert.equal(sent.length, 2);
  assert.match(
    sent[1],
    / Write these names exactly like this: Devin Way as डेविन वे\.\n\n<source>\n/,
  );
  assert.equal(
    text.hyMtMessages("x", { ...PROMPT, names: SPELLED })[0].content,
    `Reference the following translations:\nDevin Way translates to डेविन वे\n\n${text.hyMtInstruction(PROMPT)}\n\nx`,
  );
  assert.equal(
    output,
    "सर्वाइवर प्रतियोगी डेविन वे (Devin Way) को 12वें दिन बाहर कर दिया गया।",
  );
});

test("on, German source: capitals mark nouns, so nothing extra is asked", async () => {
  const german =
    "Der Hund und die Katze spielen heute im Garten, und das ist sehr schön.";
  assert.equal(detect.detectTranslateLanguage(german), "de");
  const { sent } = await run(german, true);
  assert.equal(sent.length, 1);
  assert.ok(!sent[0].startsWith("Reference"));
});

test("on, German picked: a sentence too short to detect still asks nothing extra", async () => {
  assert.equal(detect.detectTranslateLanguage("Ich brauche Hilfe."), null);
  const { sent } = await run("Ich brauche Hilfe.", true, "de");
  assert.equal(sent.length, 1);
});

const ANNOTATED =
  "सर्वाइवर प्रतियोगी डेविन वे (Devin Way) को 12वें दिन बाहर कर दिया गया।";

test("on: subtitle cues get the original too, with every timing kept", async () => {
  const srt = `1\n00:00:01,000 --> 00:00:04,000\n${SOURCE}\n`;
  const vtt = `WEBVTT\n\nintro\n00:01.000 --> 00:04.000 align:start\n${SOURCE}\n`;
  for (const file of [srt, vtt]) {
    const { output, sent } = await run(file, true);
    assert.equal(sent.length, 2);
    assert.equal(output, file.replace(SOURCE, ANNOTATED));
  }
});

test("on: a batch of cues is annotated at the first mention only", async () => {
  const srt = `1\n00:00:01,000 --> 00:00:04,000\n${SOURCE}\n\n2\n00:00:05,000 --> 00:00:08,000\n${SOURCE}\n`;
  const { output, sent } = await run(srt, true);
  assert.equal(sent.length, 2);
  assert.equal(
    output,
    `1\n00:00:01,000 --> 00:00:04,000\n${ANNOTATED}\n\n2\n00:00:05,000 --> 00:00:08,000\n${GLOSSED}\n`,
  );
});

test("off: subtitle cues go out as before", async () => {
  const srt = `1\n00:00:01,000 --> 00:00:04,000\n${SOURCE}\n`;
  const { output, sent, prompt } = await run(srt, false);
  assert.deepEqual(sent, [
    text.generalMessages(SOURCE, { ...prompt, keepNames: undefined })[0]
      .content,
  ]);
  assert.equal(output, srt.replace(SOURCE, UNGLOSSED));
});

test("on: a cue is annotated only for names in its own source", async () => {
  const srt = `1\n00:00:01,000 --> 00:00:04,000\nThe floor is wet.\n\n2\n00:00:05,000 --> 00:00:08,000\n${SOURCE}\n`;
  const { output } = await run(srt, true);
  assert.equal(
    output,
    `1\n00:00:01,000 --> 00:00:04,000\nडेविन वे गीला है।\n\n2\n00:00:05,000 --> 00:00:08,000\n${ANNOTATED}\n`,
  );
});

test("a name inside a WebVTT voice tag is left alone", () => {
  assert.equal(
    annotateNames(`<v डेविन वे>${GLOSSED}`, SPELLED, new Set()),
    `<v डेविन वे>${ANNOTATED}`,
  );
});

test("a name split by a tag is skipped, not annotated mid-word", () => {
  const names = [
    { source: "Johnson", target: "Джонсон" },
    { source: "John", target: "Джон" },
  ];
  assert.equal(
    annotateNames("Я встретил Джон<b>сон</b> и Джон.", names, new Set()),
    "Я встретил Джон<b>сон</b> и Джон (John).",
  );
  assert.equal(
    annotateNames(
      "Мак<i>Дональд</i> и Дональд.",
      [{ source: "Donald", target: "Дональд" }],
      new Set(),
    ),
    "Мак<i>Дональд</i> и Дональд (Donald).",
  );
});

test("a name the model already glossed after a closing tag is not glossed again", () => {
  assert.equal(
    annotateNames(
      "<I>Дональд</I> (Donald).",
      [{ source: "Donald", target: "Дональд" }],
      new Set(),
    ),
    "<I>Дональд</I> (Donald).",
  );
});

test("on: a German subtitle file with inline tags asks nothing extra", async () => {
  const vtt =
    "WEBVTT\n\n00:01.000 --> 00:04.000\n<i>Der Hund</i> schläft <b>unter</b> dem <i>Tisch</i>.\n\n00:05.000 --> 00:08.000\n<i>Die Katze</i> sitzt auf dem <b>Stuhl</b>.\n";
  const { sent } = await run(vtt, true);
  assert.equal(sent.length, 1);
});

test("on: a German subtitle file with an English note asks nothing extra", async () => {
  const vtt =
    "WEBVTT\n\nNOTE This file was exported from the editing suite for the review team.\n\n00:01.000 --> 00:04.000\nDer Hund schläft unter dem Tisch.\n";
  const { sent } = await run(vtt, true);
  assert.equal(sent.length, 1);
});
