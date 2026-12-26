// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  bidirectionalTarget,
  parseSampling,
  syncedScrollTop,
  withPairLanguage,
} from "../src/features/translate/translate-settings.ts";
import {
  CHAT_TRANSLATE_MODEL,
  CHAT_TRANSLATE_SAMPLING,
  CUSTOM_TRANSLATE_MODEL,
  HY_MT_SAMPLING,
  translateModelSampling,
} from "../src/features/translate/models.ts";

test("bidirectional target is the pair's other language", () => {
  assert.equal(bidirectionalTarget(["en", "zh"], "en"), "zh");
  assert.equal(bidirectionalTarget(["en", "zh"], "zh"), "en");
  assert.equal(bidirectionalTarget(["en", "zh"], "fr"), null);
  assert.equal(bidirectionalTarget(["en", "zh"], null), null);
  assert.equal(bidirectionalTarget(["en", "en"], "en"), null);
});

test("a pair the model cannot translate both ways switches nothing", () => {
  const hyMt = (code: string) => code !== "sw";
  assert.equal(bidirectionalTarget(["en", "sw"], "en", hyMt), null);
  assert.equal(bidirectionalTarget(["en", "sw"], "sw", hyMt), null);
  assert.equal(bidirectionalTarget(["en", "zh"], "en", hyMt), "zh");
});

test("picking the other side's language swaps the pair", () => {
  assert.deepEqual(withPairLanguage(["en", "zh"], 0, "fr"), ["fr", "zh"]);
  assert.deepEqual(withPairLanguage(["en", "zh"], 0, "zh"), ["zh", "en"]);
  assert.deepEqual(withPairLanguage(["en", "zh"], 1, "en"), ["zh", "en"]);
});

test("sampling outside its range falls back to the model default", () => {
  assert.equal(parseSampling(0.3, "temperature"), 0.3);
  assert.equal(parseSampling(0, "topP"), 0);
  assert.equal(parseSampling(1.5, "topP"), null);
  assert.equal(parseSampling(-1, "temperature"), null);
  assert.equal(parseSampling("0.5", "temperature"), null);
  assert.equal(parseSampling(Number.NaN, "temperature"), null);
  assert.equal(parseSampling(undefined, "topP"), null);
});

test("synced scroll keeps both panes the same fraction down", () => {
  const from = { scrollTop: 50, scrollHeight: 300, clientHeight: 200 };
  assert.equal(
    syncedScrollTop(from, {
      scrollTop: 0,
      scrollHeight: 1200,
      clientHeight: 200,
    }),
    500,
  );
  assert.equal(
    syncedScrollTop(from, {
      scrollTop: 0,
      scrollHeight: 100,
      clientHeight: 200,
    }),
    0,
  );
  assert.equal(
    syncedScrollTop(
      { scrollTop: 0, scrollHeight: 200, clientHeight: 200 },
      { scrollTop: 0, scrollHeight: 900, clientHeight: 200 },
    ),
    0,
  );
});

test("each model's default sampling is the one its runs send", () => {
  assert.equal(
    translateModelSampling("hy-mt3-1.8b", null)?.temperature,
    HY_MT_SAMPLING.temperature,
  );
  assert.equal(translateModelSampling("hy-mt3-30b-a3b", null)?.top_p, 1);
  assert.equal(translateModelSampling(CHAT_TRANSLATE_MODEL, null), null);
  const chat = {
    id: "unsloth/Qwen3-0.6B-GGUF",
    name: "Qwen3",
    variant: null,
    sizeBytes: null,
  };
  assert.equal(translateModelSampling(CUSTOM_TRANSLATE_MODEL, chat), null);
});

test("the chat defaults shown in Translate settings match the chat request", () => {
  const source = readFileSync(
    new URL("../src/features/chat/utils/chat-title.ts", import.meta.url),
    "utf8",
  );
  assert.match(
    source,
    new RegExp(`\\{ temperature: ${CHAT_TRANSLATE_SAMPLING.temperature} \\}`),
  );
  assert.match(
    source,
    new RegExp(`\\{ top_p: ${CHAT_TRANSLATE_SAMPLING.top_p} \\}`),
  );
});
