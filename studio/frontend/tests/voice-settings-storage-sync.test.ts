// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";
import * as zustandMiddleware from "zustand/middleware";

import * as audioCppCatalog from "../src/features/audio/audio-cpp-catalog.ts";
import * as sttContext from "../src/features/settings/stores/stt-context.ts";
import * as sttVocabulary from "../src/features/settings/stores/stt-vocabulary.ts";
import * as sttModelCatalog from "../src/features/settings/stores/stt-model-catalog.ts";
import * as openAIModelCatalog from "../src/features/settings/api/openai-model-catalog.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { store, fireWindowEvent } = installLocalStorageFake();
const KEY = "unsloth_voice_settings";

const {
  resetVoicePreferences,
  useVoiceSettingsStore,
  resolveModelDictationLanguage,
} = loadWithStubs<
  typeof import("../src/features/settings/stores/voice-settings-store.ts")
>(
  new URL("../src/features/settings/stores/voice-settings-store.ts", import.meta.url),
  {
    "@/lib/api-base": { isTauri: false },
    "../../audio/audio-cpp-catalog": audioCppCatalog,
    zustand,
    "zustand/middleware": zustandMiddleware,
    "./stt-model-catalog": sttModelCatalog,
    "./stt-context": sttContext,
    "./stt-vocabulary": sttVocabulary,
    "../api/stt-device": { syncSttDevicePreference: () => undefined },
    "./default-dictation-dictionary": { DEFAULT_DICTATION_DICTIONARY_WORDS: [] },
    "../api/openai-model-catalog": openAIModelCatalog,
  },
);

const saved = () => JSON.parse(store.get(KEY) ?? "{}").state;

test("a save in this window keeps what another window added", () => {
  useVoiceSettingsStore.getState().setTtsRate(1.5);
  store.set(
    KEY,
    JSON.stringify({
      state: {
        ...saved(),
        collections: saved().collections.map(
          (c: { words: string[] }, i: number) =>
            i === 0 ? { ...c, words: [...c.words, "Zephyrine"] } : c,
        ),
        recentDictations: [{ id: "d1", text: "hello there", at: 1 }],
      },
      version: 1,
    }),
  );
  fireWindowEvent("storage", { key: KEY });
  useVoiceSettingsStore.getState().setAutoReadAloud(true);
  assert.ok(saved().collections.some((c: { words: string[] }) => c.words.includes("Zephyrine")));
  assert.deepEqual(
    saved().recentDictations.map((d: { text: string }) => d.text),
    ["hello there"],
  );
  assert.equal(saved().ttsRate, 1.5);
  assert.equal(saved().autoReadAloud, true);
});

test("writes to other keys leave the settings alone", () => {
  const before = useVoiceSettingsStore.getState().dictionary;
  fireWindowEvent("storage", { key: "unsloth_theme" });
  assert.equal(useVoiceSettingsStore.getState().dictionary, before);
});

test("picking a built-in speaker remembers its model for a reload after an idle unload", () => {
  useVoiceSettingsStore.getState().setTtsStudioLastModel("org/other-tts");
  useVoiceSettingsStore.getState().setTtsStudioBuiltinVoice("org/Qwen3-TTS-GGUF:Q8_0", "ryan");
  assert.equal(saved().ttsStudioLastModel, "org/Qwen3-TTS-GGUF:Q8_0");
  assert.deepEqual(saved().ttsStudioBuiltinVoices, { "org/qwen3-tts-gguf": "ryan" });
});

test("TinyASR Auto language resolves from the pinned quant in the store", () => {
  useVoiceSettingsStore.getState().setSttGgufVariant("tinyasr-hi-mr-ur-q4_0");
  assert.equal(
    resolveModelDictationLanguage("amx-community/TinyASR-GGUF", "auto"),
    "hi-IN",
  );
  assert.equal(
    resolveModelDictationLanguage("amx-community/TinyASR-GGUF", "en-US"),
    "hi-IN",
  );
  useVoiceSettingsStore.getState().setSttGgufVariant("");
});

test("reset keeps only saved dictations, including another window's latest entry", async () => {
  const voice = useVoiceSettingsStore.getState();
  voice.clearRecentDictations();
  voice.setTtsRate(1.5);
  voice.addRecentDictation("unsent message", "chat-1");
  const other = { id: "other", text: "another draft", at: 2, chatId: "chat-2" };
  const recentDictations = [other, ...saved().recentDictations];
  // The other window wrote before its storage event reached this window.
  store.set(KEY, JSON.stringify({
    version: 1,
    state: { ...saved(), recentDictations: [...recentDictations, { text: "" }] },
  }));

  resetVoicePreferences();
  assert.deepEqual(JSON.parse(store.get(KEY) ?? "null"), {
    version: 1,
    state: { recentDictations },
  });
  await useVoiceSettingsStore.persist.rehydrate();
  assert.deepEqual(useVoiceSettingsStore.getState().recentDictations, recentDictations);
  assert.equal(useVoiceSettingsStore.getState().ttsRate, 1);

  voice.clearRecentDictations();
  resetVoicePreferences();
  assert.equal(store.has(KEY), false);
  await useVoiceSettingsStore.persist.rehydrate();
  assert.deepEqual(useVoiceSettingsStore.getState().recentDictations, []);
});

test("reset never restores stale dictations from memory", () => {
  useVoiceSettingsStore.getState().addRecentDictation("since deleted");
  for (const value of [null, "{", JSON.stringify({ state: { recentDictations: [] } })]) {
    if (value === null) store.delete(KEY);
    else store.set(KEY, value);
    resetVoicePreferences();
    assert.equal(store.has(KEY), false);
  }
});
