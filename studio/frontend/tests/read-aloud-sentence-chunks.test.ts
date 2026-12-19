// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Read aloud on a backend engine speaks a reply sentence by sentence: the first sentence alone
// for a fast start, the next chunk synthesizing while the current one plays.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import * as speechText from "../src/features/chat/voice/speech-text.ts";
import * as ttsChunkPlan from "../src/features/chat/voice/tts-chunk-plan.ts";
import * as modelCatalog from "../src/features/settings/api/openai-model-catalog.ts";
import * as formatError from "../src/lib/format-fastapi-error.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Utterance = { status: { type: string }; cancel: () => void };
type Adapter = {
  readAloudChunks: (text: string) => string[];
  StudioSpeechSynthesisAdapter: new () => {
    speak: (text: string, lang?: string, options?: { systemFallback?: boolean }) => Utterance;
  };
};

class FakeAudio {
  static live: FakeAudio[] = [];
  listeners: Record<string, () => void> = {};
  paused = false;
  playbackRate = 1;
  volume = 1;
  src: string;
  constructor(src: string) {
    this.src = src;
    FakeAudio.live.push(this);
  }
  addEventListener(type: string, fn: () => void) {
    this.listeners[type] = fn;
  }
  removeAttribute() {}
  pause() {
    this.paused = true;
  }
  async play() {}
  end() {
    this.listeners.ended?.();
  }
}

function load(failFrom = Infinity, engine = "studio", linuxVoice: object = { canProbeLinuxVoice: () => false }) {
  const spoken: string[] = [];
  const answers: ((v: unknown) => void)[] = [];
  const adapter = loadWithStubs<Adapter>(
    new URL("../src/features/chat/adapters/studio-speech-synthesis-adapter.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (input: string, init?: { body?: string }) => {
          if (input === "/api/inference/loaded-models" || input === "/v1/models") return { ok: true, status: 200, json: async () => ({ data: [] }) };
          spoken.push(JSON.parse(init?.body ?? "{}").messages[0].content);
          await new Promise((resolve) => answers.push(resolve));
          if (spoken.length > failFrom) {
            return { ok: false, status: 400, json: async () => ({ detail: "No model loaded" }) };
          }
          return { ok: true, status: 200, json: async () => ({ audio: { data: String(spoken.length) } }) };
        },
      },
      "../../settings/api/openai-model-catalog": modelCatalog,
      "@/lib/format-fastapi-error": formatError,
      "../search-images/search-images": { stripSearchImageTokens: (text: string) => text },
      "../voice/speech-text": speechText,
      "../voice/linux-system-voice": linuxVoice,
      "../voice/speech-routing": { routeSpeech: () => null, speechIsAutomatic: () => false },
      "../voice/read-aloud-selection": { takeReadSelection: () => null },
      "../voice/speech-model-loader": { ensureSpeechModel: async () => "", SpeechModelNotLoadedError: class extends Error {} },
      "../voice/tts-chunk-plan": ttsChunkPlan,
      "../utils/speech-text": { markdownToSpeechText: (text: string) => text },
      "../stores/external-providers-store": { useExternalProvidersStore: { getState: () => ({}) } },
      "../api/providers-api": { encryptProviderApiKey: async () => "" },
      "../external-providers": { getExternalProviderApiKey: () => "" },
      "@/features/settings/stores/voice-settings-store": {
        useVoiceSettingsStore: {
          getState: () => ({ ttsEngine: engine, ttsStudioVoiceId: "", ttsRate: 1, ttsPitch: 1, ttsVolume: 1 }),
        },
      },
      "@/lib/toast": { toast: { error: () => {}, warning: () => {}, info: () => {} } },
      "@/features/audio/audio-workspace-constants": { TTS_MAX_TOKENS: 1000 },
    },
  );
  return { adapter, spoken, answers };
}

const tick = async (n = 20) => {
  for (let i = 0; i < n; i++) await new Promise((resolve) => setTimeout(resolve, 0));
};

const REPLY =
  "Paris is the capital of France. It sits on the Seine. It has about two million people. " +
  "The Eiffel Tower was finished in 1889 for the World's Fair. Dr. Smith said it was 3.5 times taller than planned.";

test("the first chunk is one sentence; later ones merge up to the budget without splitting one", () => {
  const { adapter } = load();
  const chunks = adapter.readAloudChunks(REPLY);
  assert.equal(chunks[0], "Paris is the capital of France.");
  assert.ok(chunks.length >= 2);
  for (const chunk of chunks.slice(1)) assert.ok(chunk.length <= ttsChunkPlan.TTS_CHUNK_MAX_CHARS);
  assert.equal(chunks.join(" "), REPLY);
  assert.ok(chunks.some((c) => c.includes("Dr. Smith said it was 3.5 times")));
});

test("a one-sentence reply is one request, as before", () => {
  const { adapter } = load();
  assert.deepEqual(adapter.readAloudChunks("Done."), ["Done."]);
});

test("playback starts after the first chunk and the next one synthesizes while it plays", async () => {
  FakeAudio.live = [];
  (globalThis as { Audio?: unknown }).Audio = FakeAudio;
  const { adapter, spoken, answers } = load();
  const utterance = new adapter.StudioSpeechSynthesisAdapter().speak(REPLY);
  await tick();
  assert.deepEqual(spoken, ["Paris is the capital of France."]);
  answers.shift()?.(undefined);
  await tick();
  assert.equal(utterance.status.type, "running", "the first chunk plays before the rest exists");
  assert.equal(FakeAudio.live.length, 1);
  assert.equal(spoken.length, 2, "the second chunk is already synthesizing during playback");
  const total = adapter.readAloudChunks(REPLY).length;
  for (let i = 1; i < total; i++) {
    answers.shift()?.(undefined);
    await tick();
    assert.notEqual(utterance.status.type, "ended");
    FakeAudio.live[i - 1]?.end();
    await tick();
  }
  FakeAudio.live[total - 1]?.end();
  await tick();
  assert.equal(FakeAudio.live.length, total);
  assert.equal(utterance.status.type, "ended");
  assert.deepEqual(spoken, adapter.readAloudChunks(REPLY));
});

for (const systemFallback of [true, false]) test(`a missing speech model mid-reply ${systemFallback ? "resumes on the device voice at the first unplayed chunk" : "ends with an error when the caller asked for no fallback"}`, async () => {
  FakeAudio.live = [];
  const said: string[] = [];
  const g = globalThis as Record<string, unknown>;
  g.Audio = FakeAudio;
  g.window = g;
  g.speechSynthesis = { getVoices: () => [], cancel: () => {}, speak: (u: { text: string }) => said.push(u.text) };
  g.SpeechSynthesisUtterance = class {
    text: string;
    constructor(text: string) {
      this.text = text;
    }
    addEventListener() {}
  };
  try {
    const { adapter, answers } = load(1);
    const u = new adapter.StudioSpeechSynthesisAdapter().speak(REPLY, "en", { systemFallback });
    await tick();
    answers.shift()?.(undefined);
    await tick();
    answers.shift()?.(undefined);
    await tick();
    FakeAudio.live[0]?.end();
    await tick();
    const chunks = adapter.readAloudChunks(REPLY);
    assert.deepEqual(said, systemFallback ? [chunks.slice(1).join(" ")] : []);
    assert.equal(u.status.type, systemFallback ? "running" : "ended");
  } finally {
    Reflect.deleteProperty(g, "window");
    Reflect.deleteProperty(g, "speechSynthesis");
    Reflect.deleteProperty(g, "SpeechSynthesisUtterance");
  }
});

test("cancel stops playback and requests nothing further", async () => {
  FakeAudio.live = [];
  (globalThis as { Audio?: unknown }).Audio = FakeAudio;
  const { adapter, spoken, answers } = load();
  const utterance = new adapter.StudioSpeechSynthesisAdapter().speak(REPLY);
  await tick();
  answers.shift()?.(undefined);
  await tick();
  utterance.cancel();
  answers.shift()?.(undefined);
  await tick();
  assert.equal(FakeAudio.live[0]?.paused, true);
  assert.equal(FakeAudio.live.length, 1, "the chunk that landed after cancel never plays");
  assert.equal(spoken.length, 2);
  assert.equal(utterance.status.type, "ended");
});

test("an initialism before a lowercase word stays in its sentence", () => {
  assert.deepEqual(speechText.splitIntoSentences("The U.S. is large. It has fifty states."), [
    "The U.S. is large.",
    "It has fifty states.",
  ]);
  assert.deepEqual(speechText.splitIntoSentences("See e.g. the docs. Then run it."), [
    "See e.g. the docs.",
    "Then run it.",
  ]);
  assert.deepEqual(speechText.splitIntoSentences("See e.g., the docs. In the U.S., prices rose."), [
    "See e.g., the docs.",
    "In the U.S., prices rose.",
  ]);
  // A capital after one is a real boundary.
  assert.deepEqual(speechText.splitIntoSentences("Born in the U.S. He moved later."), [
    "Born in the U.S.",
    "He moved later.",
  ]);
});

test("a dot with no space after it (.75, .env) stays inside its token", () => {
  assert.deepEqual(speechText.splitIntoSentences("Set the threshold to .75. Then retry."), [
    "Set the threshold to .75.",
    "Then retry.",
  ]);
  assert.deepEqual(speechText.splitIntoSentences("It costs $.50 now. Use -.5 here."), ["It costs $.50 now.", "Use -.5 here."]);
  assert.deepEqual(speechText.splitIntoSentences("Run ./train.py to start. Then wait."), [
    "Run ./train.py to start.",
    "Then wait.",
  ]);
  assert.deepEqual(speechText.splitIntoSentences("10\n.75"), ["10", ".75"]);
  assert.deepEqual(speechText.splitIntoSentences("Use .env for the key. Then restart."), [
    "Use .env for the key.",
    "Then restart.",
  ]);
});

test("a subscriber that cancels on the running notification gets no playback", async () => {
  FakeAudio.live = [];
  (globalThis as { Audio?: unknown }).Audio = FakeAudio;
  const { adapter, answers } = load();
  const utterance = new adapter.StudioSpeechSynthesisAdapter().speak(REPLY) as Utterance & {
    subscribe: (cb: () => void) => () => void;
  };
  utterance.subscribe(() => {
    if (utterance.status.type === "running") utterance.cancel();
  });
  await tick();
  answers.shift()?.(undefined);
  await tick();
  assert.equal(FakeAudio.live.length, 0);
  assert.equal(utterance.status.type, "ended");
});

test("a closing quote ends its sentence without swallowing the next one", () => {
  assert.deepEqual(speechText.splitIntoSentences('The sign read "Stop." Then we left.'), [
    'The sign read "Stop."',
    "Then we left.",
  ]);
  assert.deepEqual(speechText.splitIntoSentences("It ended (finally.) Good."), [
    "It ended (finally.)",
    "Good.",
  ]);
});

test("punctuation left after a sentence is never its own chunk", () => {
  assert.deepEqual(speechText.splitIntoSentences("He said \u201cHello.\u201d"), ["He said \u201cHello.\u201d"]);
  assert.deepEqual(speechText.splitIntoSentences('"Done.".'), ['"Done.".']);
  assert.deepEqual(speechText.splitIntoSentences("She said \u201cGo.\u201d Then we left."), [
    "She said \u201cGo.\u201d",
    "Then we left.",
  ]);
});

test("a dot inside a name like llama.cpp or config.json is not a boundary", () => {
  assert.deepEqual(speechText.splitIntoSentences("It runs in llama.cpp, Ollama and vLLM. Then go."), [
    "It runs in llama.cpp, Ollama and vLLM.",
    "Then go.",
  ]);
  assert.deepEqual(speechText.splitIntoSentences("Open config.json now. Visit unsloth.ai today."), [
    "Open config.json now.",
    "Visit unsloth.ai today.",
  ]);
});

test("an abbreviation that ends a sentence still ends it", () => {
  assert.deepEqual(speechText.splitIntoSentences("I brought apples, oranges, etc. Then I went home."), [
    "I brought apples, oranges, etc.",
    "Then I went home.",
  ]);
  assert.deepEqual(speechText.splitIntoSentences("Fruit, nuts, etc. are fine. Ask Dr. Smith. It is Python vs. Rust."), [
    "Fruit, nuts, etc. are fine.",
    "Ask Dr. Smith.",
    "It is Python vs. Rust.",
  ]);
});

test("an initial in a name stays with the surname", () => {
  assert.deepEqual(speechText.splitIntoSentences("J. Smith wrote it. Then he left."), ["J. Smith wrote it.", "Then he left."]);
  assert.deepEqual(speechText.splitIntoSentences("J. R. R. Tolkien wrote it."), ["J. R. R. Tolkien wrote it."]);
  assert.deepEqual(speechText.splitIntoSentences("Ask John F. Kennedy about it."), ["Ask John F. Kennedy about it."]);
  // After a lowercase word a single letter ends the sentence.
  assert.deepEqual(speechText.splitIntoSentences("Pick option A. Then run it."), ["Pick option A.", "Then run it."]);
});

test("Linux system speech carries the translation language and settings and stops without a model request", async () => {
  const calls: unknown[] = [];
  const linux = {
    canProbeLinuxVoice: () => true,
    linuxVoiceAvailable: async () => true,
    speakLinuxVoice: (speech: unknown, onEnd: (reason: string) => void) => {
      calls.push(speech);
      return () => onEnd("cancelled");
    },
  };
  const { adapter, spoken } = load(Infinity, "system", linux);
  const utterance = new adapter.StudioSpeechSynthesisAdapter().speak("Bonjour.", "fr");
  await tick(1);
  assert.deepEqual(calls, [{ text: "Bonjour.", lang: "fr", rate: 1, pitch: 1, volume: 1 }]);
  assert.equal(utterance.status.type, "running");
  utterance.cancel();
  assert.equal(utterance.status.type, "ended");
  assert.deepEqual(spoken, []);
});

test("a stop during Linux voice discovery prevents late speech or model generation", async () => {
  let resolve!: (available: boolean) => void;
  let starts = 0;
  const { adapter, spoken } = load(Infinity, "system", {
    canProbeLinuxVoice: () => true,
    linuxVoiceAvailable: () => new Promise<boolean>((done) => { resolve = done; }),
    speakLinuxVoice: () => { starts++; },
  });
  const utterance = new adapter.StudioSpeechSynthesisAdapter().speak("Stop me.");
  utterance.cancel();
  resolve(true);
  await tick(1);
  assert.equal(utterance.status.type, "ended");
  assert.equal(starts, 0);
  assert.deepEqual(spoken, []);
});

test("a desktop without Speech Dispatcher keeps the existing Unsloth model path", async () => {
  const { adapter, spoken, answers } = load(Infinity, "system", {
    canProbeLinuxVoice: () => true,
    linuxVoiceAvailable: async () => false,
  });
  const utterance = new adapter.StudioSpeechSynthesisAdapter().speak("Hello.");
  await tick(1);
  assert.deepEqual(spoken, ["Hello."]);
  utterance.cancel();
  answers.shift()?.(undefined);
});

test("Translate falls back to Linux speech at the first unplayed sentence after a model unload", async () => {
  FakeAudio.live = [];
  (globalThis as { Audio?: unknown }).Audio = FakeAudio;
  const said: string[] = [];
  let probes = 0;
  const { adapter, answers } = load(1, "studio", {
    canProbeLinuxVoice: () => true,
    linuxVoiceAvailable: async () => { probes++; return true; },
    speakLinuxVoice: (speech: { text: string; lang: string }) => {
      assert.equal(speech.lang, "en");
      said.push(speech.text);
      return () => {};
    },
  });
  const u = new adapter.StudioSpeechSynthesisAdapter().speak(REPLY, "en", { systemFallback: true });
  await tick(1);
  answers.shift()?.(undefined);
  await tick();
  assert.equal(probes, 0, "a loaded model does not need to discover native voices");
  answers.shift()?.(undefined);
  await tick(1);
  FakeAudio.live[0].end();
  await tick(1);
  assert.deepEqual(said, [adapter.readAloudChunks(REPLY).slice(1).join(" ")]);
  assert.equal(u.status.type, "running");
});

test("Read aloud reads only the selection inside its own reply", async () => {
  const { readSelectionNext, selectedTextWithin, takeReadSelection } = await import(
    "../src/features/chat/voice/read-aloud-selection.ts"
  );
  const reply = { contains: (node: unknown) => node === "inside" } as unknown as Element;
  const selection = (start: string, end: string, text: string, collapsed = false) =>
    ({
      isCollapsed: collapsed,
      rangeCount: 1,
      getRangeAt: () => ({ startContainer: start, endContainer: end }),
      toString: () => text,
    }) as unknown as Selection;
  assert.equal(selectedTextWithin(reply, selection("inside", "inside", "  just this  ")), "just this");
  // Spilling into another reply, or nothing selected, keeps the whole reply.
  assert.equal(selectedTextWithin(reply, selection("inside", "outside", "too much")), null);
  assert.equal(selectedTextWithin(reply, selection("inside", "inside", "", true)), null);
  assert.equal(selectedTextWithin(null, selection("inside", "inside", "x")), null);

  readSelectionNext("just this", 1000);
  assert.equal(takeReadSelection(1500), "just this");
  // Taken once, so a later read (auto read aloud, another reply) gets the whole text.
  assert.equal(takeReadSelection(1600), null);
  readSelectionNext("stale", 1000);
  assert.equal(takeReadSelection(5000), null);
});

test("the adapter swaps in the selection after routing, and the button records it first", () => {
  const adapter = readFileSync(
    new URL("../src/features/chat/adapters/studio-speech-synthesis-adapter.ts", import.meta.url),
    "utf8",
  );
  assert.match(
    adapter,
    /const routed = routeSpeech\(spokenText\);[\s\S]*?const selected = takeReadSelection\(\);[\s\S]*?selected \?\? \(routed \? routed\.text : spokenText\)/,
  );
  const thread = readFileSync(new URL("../src/components/assistant-ui/thread.tsx", import.meta.url), "utf8");
  assert.match(
    thread,
    /<ActionBarPrimitive\.Speak asChild=\{true\}>\s*<TooltipIconButton[\s\S]*?onClickCapture=\{\(event\) =>\s*readSelectionNext\(\s*selectedTextWithin\(/,
  );
});
