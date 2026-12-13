// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import type * as Runner from "../src/features/translate/translate-runner.ts";
import * as detect from "../src/features/translate/detect-language.ts";
import * as names from "../src/features/translate/translate-names.ts";
import * as subtitles from "../src/features/translate/translate-subtitles.ts";
import * as text from "../src/features/translate/translate-text.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { annotateNames, nameInsideName, spellingWithin } = names;

test("a surname is inside its full name, a full name is not inside itself", () => {
  assert.equal(nameInsideName("Way", "Devin Way"), true);
  assert.equal(nameInsideName("Devin", "Devin Way"), true);
  assert.equal(nameInsideName("Picard", "Jean-Luc Picard"), true);
  assert.equal(nameInsideName("Devin Way", "Devin Way"), false);
  assert.equal(nameInsideName("Way", "Waylon Park"), false);
  assert.equal(nameInsideName("Luc Picard", "Jean-Luc Picard"), false);
  assert.equal(nameInsideName("Way", "Devin"), false);
});

test("a spelling sits within another when equal or as a word, a hyphenated piece or an unspaced run", () => {
  assert.equal(spellingWithin("Йорк", "Нью-Йорк"), true);
  assert.equal(spellingWithin("वे", "डेविन वे"), true);
  assert.equal(spellingWithin("约克", "纽约约克郡"), true);
  assert.equal(spellingWithin("ヨーク", "ニューヨーク"), true);
  // Korean writes a full name as one word: Kim inside Kim Jong Un.
  assert.equal(spellingWithin("김", "김정은"), true);
  assert.equal(spellingWithin("Ан", "Анна Каренина"), false);
  assert.equal(spellingWithin("रास्ता", "डेविन वे"), false);
  assert.equal(spellingWithin("Эверест", "Эверест"), true);
  assert.equal(spellingWithin("", "Нью-Йорк"), false);
});

test("a spelling left out of the guide still makes a shared one ambiguous", () => {
  // John Smith, John and Ioannis: John came back as Ioannis and was left out.
  const spelled = [
    { source: "John Smith", target: "Τζον Σμιθ" },
    { source: "Ioannis", target: "Ιωάννης" },
  ];
  assert.equal(
    annotateNames("Τζον Σμιθ, Ιωάννης, Ιωάννης.", spelled, new Set(), [
      "Ιωάννης",
    ]),
    "Τζον Σμιθ (John Smith), Ιωάννης, Ιωάννης.",
  );
});

test("a spelling left out of the guide still claims its mentions", () => {
  // John Smith came back as Ιωάννης Σμιθ and was left out; Ioannis must not
  // match inside it.
  const spelled = [
    { source: "John Smith Junior", target: "Τζον Σμιθ Τζούνιορ" },
    { source: "Ioannis", target: "Ιωάννης" },
  ];
  assert.equal(
    annotateNames("Ιωάννης Σμιθ, Ιωάννης.", spelled, new Set(), [
      "Ιωάννης Σμιθ",
    ]),
    "Ιωάννης Σμιθ, Ιωάννης (Ioannis).",
  );
});

// Asked alone, "Way" comes back as the common word for a path.
const PROBES: Record<string, string> = {
  "Devin Way": "डेविन वे",
  Way: "मार्ग",
  Rose: "Роза",
  "Peter Rose": "Питер Роуз",
};

async function translate(
  source: string,
  passage: (content: string) => string = () => "डेविन वे चले गए।",
): Promise<{ guides: string[]; output: string }> {
  const sent: string[] = [];
  const runner = loadWithStubs<typeof Runner>(
    new URL("../src/features/translate/translate-runner.ts", import.meta.url),
    {
      "@/features/auth": { getAuthToken: () => null },
      "@/lib/api-base": { apiUrl: (path: string) => path },
      "@/features/chat/api/chat-api": {
        streamChatCompletions: async function* (request: {
          messages: { content: string }[];
        }) {
          const content = request.messages[0].content;
          sent.push(content);
          const asked = content.match(/<source>\n([^\n]*)\n<\/source>$/)?.[1];
          const reply = PROBES[asked ?? ""] ?? passage(content);
          yield {
            choices: [{ delta: { content: reply }, finish_reason: "stop" }],
          };
        },
      },
      "@/features/chat/external-providers": {
        isExternalModelId: () => true,
        parseExternalModelId: () => null,
      },
      "@/features/chat/stores/chat-runtime-store": {},
      "@/features/chat/utils/chat-title": {
        buildTitleRequest: async (model: string) => ({
          model,
          messages: [],
          stream: true,
        }),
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
        ) => text.generalMessages(source, options),
      },
      "./quant-on-disk": {},
      "./translate-names": names,
      "./translate-subtitles": subtitles,
      "./translate-text": text,
    },
  );
  const { output } = await runner.runTranslation({
    text: source,
    prompt: {
      sourceName: null,
      targetName: "Hindi",
      mode: "automatic",
      tone: "default",
      keepNames: true,
      sourceCode: "en",
    },
    modelId: "custom" as never,
    custom: { id: "external::p::m", name: "m" } as never,
    signal: new AbortController().signal,
    onPhase: () => {},
    onOutput: () => {},
  });
  const guides = sent.flatMap(
    (content) =>
      content.match(/Write these names exactly like this: (.*)\.\n/)?.[1] ?? [],
  );
  return { guides, output };
}

const guides = async (source: string) => (await translate(source)).guides;

test("a surname spelled unlike its full name stays out of the guide", async () => {
  assert.deepEqual(
    await guides("Survivor contestant Devin Way left. Later, Way said hi."),
    ["Devin Way as डेविन वे"],
  );
});

test("a surname alone in a later passage is checked against its full name", async () => {
  const pad = "the crew rested by the shore. ".repeat(33);
  assert.deepEqual(
    await guides(
      `Survivor contestant Devin Way left, ${pad}\n\nLater, Way said hi.`,
    ),
    ["Devin Way as डेविन वे"],
  );
});

test("a subtitle cue drops the label of a surname its batch left out", async () => {
  const cue = (n: number, line: string) =>
    `${n}\n00:00:0${n},000 --> 00:00:0${n},500\n${line}\n`;
  const long = `I picked a flower for Rose, ${"and walked home slowly. ".repeat(42)}`;
  const { output } = await translate(
    [
      cue(1, long),
      cue(2, "Then Peter Rose waved."),
      cue(3, "Later, Rose wilted."),
    ].join("\n"),
    (content) =>
      content.includes("Peter Rose waved")
        ? "1. Потом Питер Роуз помахал.\n2. Позже Роза завяла."
        : "Я сорвал цветок для Розы.",
  );
  assert.match(output, /Позже Роза завяла\./);
  assert.doesNotMatch(output, /\(Rose\)/);
});
