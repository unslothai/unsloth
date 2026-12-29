// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as asideWarm from "../src/features/chat/voice/aside-warm.ts";
import * as speechText from "../src/features/chat/voice/speech-text.ts";
import * as clipLedger from "../src/features/chat/voice/tts-clip-ledger.ts";
import * as chunkPlan from "../src/features/chat/voice/tts-chunk-plan.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Player = typeof import("../src/features/chat/hooks/use-tts-player.ts");

function player() {
  const said: string[] = [];
  const voice = { selectedVoiceModelId: "pocket-tts", selectedVoiceVariant: "english", selectedVoiceId: "", params: {} };
  const sources: { onended: (() => void) | null; stopped: boolean }[] = [];
  const ctx = {
    currentTime: 0,
    state: "running",
    destination: {},
    resume: () => Promise.resolve(),
    decodeAudioData: () =>
      Promise.resolve({ duration: 1, length: 1, numberOfChannels: 1, sampleRate: 1, getChannelData: () => new Float32Array(1) }),
    createBuffer: () => ({ duration: 1, length: 1, sampleRate: 1, getChannelData: () => new Float32Array(1) }),
    createBufferSource() {
      const source = { onended: null, stopped: false, buffer: null, connect() {}, start() {}, stop() { source.stopped = true; } };
      sources.push(source);
      return source;
    },
    addEventListener() {},
    removeEventListener() {},
  };
  Object.assign(globalThis, { requestAnimationFrame: () => 1, cancelAnimationFrame: () => {} });
  const { useTtsPlayer } = loadWithStubs<Player>(
    new URL("../src/features/chat/hooks/use-tts-player.ts", import.meta.url),
    {
      react: {
        useCallback: (fn: unknown) => fn,
        useEffect: () => {},
        useRef: (current: unknown) => ({ current }),
        useState: (value: unknown) => [typeof value === "function" ? value() : value, () => {}],
      },
      "@/features/chat/adapters/studio-speech-synthesis-adapter": {
        generateStudioTtsClip: (sentence: string) => {
          said.push(sentence);
          return Promise.resolve({ url: "data:audio/wav;base64,AA==" });
        },
      },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => voice },
      },
      "@/lib/toast": { toast: { error: () => {} } },
      "../voice/speech-text": speechText,
      "@/i18n": { translate: (key: string) => key, getLocale: () => "en" },
      "../../translate/detect-language": { detectTranslateLanguage: () => "en" },
      "../../settings/stores/voice-settings-store": {
        voiceTtsOptionsKey: (id: string) => id,
        useVoiceSettingsStore: {
          getState: () => ({ clauseFirstChunk: false, speechNormalize: false, dictationLanguage: "en", voiceTtsOptions: {} }),
        },
      },
      "../voice/aside-warm": asideWarm,
      "../voice/speech-normalize": {},
      "../voice/tts-chunk-plan": chunkPlan,
      "../voice/tts-clip-clean": { cleanTtsClip: (channels: unknown) => channels },
      "../voice/tts-clip-ledger": clipLedger,
      "../voice/voice-loop-bridge": { getVoicePlayContext: () => ctx, voiceOutputLevel: { current: 0 }, settleVoiceTurn: () => {} },
      "../voice/voice-models": {
        voiceTtsCanClone: () => false,
        isChatModelVoice: () => false,
        voiceVariesPerSentence: () => false,
        voiceSpeakerFor: () => "",
        cutAbortsSpeechRequest: () => false,
      },
      "../voice/voice-pin": { voicePinGeneration: () => 0 },
      "../voice/voice-spectrum": { outputSpectrumNode: () => ({}) },
      "../voice/voice-trace": { voiceTrace: () => {} },
      "../voice/voice-tts-options": { voiceModeRequestOptions: () => undefined },
    },
  );
  let ends = 0;
  const tts = useTtsPlayer(() => (ends += 1));
  return { tts, said, sources, voice, ends: () => ends };
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

test("a continued reply plays on after the clip still sounding and repeats nothing", async () => {
  const p = player();
  p.tts.beginStream();
  p.tts.endStream("One is first. Two is");
  await sleep(120);
  assert.deepEqual(p.said, ["One is first.", "Two is."]);
  assert.equal(p.tts.continueStream(), true);
  // The continued reply repeats what it resumes.
  p.tts.endStream("One is first. Two is second. Three is last.");
  p.sources[0].onended?.();
  p.sources[1].onended?.();
  await sleep(150);
  assert.deepEqual(p.said, ["One is first.", "Two is.", "second. Three is last."]);
  assert.equal(p.sources.some((source) => source.stopped), false);
  assert.equal(p.ends(), 0);
  for (const source of p.sources) source.onended?.();
  await sleep(400);
  assert.equal(p.ends(), 1);
});

test("a reply continued as its last clip drains is still spoken", async () => {
  const p = player();
  p.tts.speak("One is first.");
  await sleep(80);
  p.sources[0].onended?.();
  await sleep(100);
  assert.equal(p.tts.continueStream(), true);
  p.tts.endStream("One is first. Two is second.");
  await sleep(300);
  assert.deepEqual(p.said, ["One is first.", "Two is second."]);
  p.tts.stop();
});

test("another variant of the same voice model never plays the asides the last one made", async () => {
  const p = player();
  await p.tts.warmAsides(["Hmm."]);
  await p.tts.warmAsides(["Hmm."]);
  assert.deepEqual(p.said, ["Hmm."]);
  p.voice.selectedVoiceVariant = "german";
  await p.tts.warmAsides(["Hmm."]);
  assert.deepEqual(p.said, ["Hmm.", "Hmm."]);
});

test("a stream that finished or was cut is not reopened", () => {
  const p = player();
  assert.equal(p.tts.continueStream(), false);
  p.tts.beginStream();
  p.tts.stop();
  assert.equal(p.tts.continueStream(), false);
});

test("every run says whether it continues a reply before it is marked running", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const note = adapter.search(
    /noteContinuedText\(\s*unstable_threadId \?\? useChatRuntimeStore\.getState\(\)\.activeThreadId,\s*readContinuationRequest\(runConfig\)/,
  );
  assert.ok(note > 0 && note < adapter.indexOf("setThreadRunning(threadKey, true"));
});

test("a chat never reads the text another chat's run continues", () => {
  const bridge = loadWithStubs<typeof import("../src/features/chat/voice/voice-loop-bridge.ts")>(
    new URL("../src/features/chat/voice/voice-loop-bridge.ts", import.meta.url),
    { react: { useSyncExternalStore: () => false } },
  );
  bridge.noteContinuedText("main", "");
  bridge.noteContinuedText("side", "One. Two");
  assert.equal(bridge.getContinuedText("main"), "");
  assert.equal(bridge.getContinuedText("side"), "One. Two");
  bridge.noteContinuedText("side", "");
  assert.equal(bridge.getContinuedText("side"), "");
});
