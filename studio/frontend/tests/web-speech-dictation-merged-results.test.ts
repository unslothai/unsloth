// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as dictationOutcome from "../src/features/chat/adapters/dictation-outcome.ts";
import * as dictationProgress from "../src/features/chat/adapters/dictation-progress.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Result = [transcript: string, isFinal: boolean];

class FakeRecognition extends EventTarget {
  static last: FakeRecognition | null = null;
  lang = "";
  continuous = false;
  interimResults = false;

  constructor() {
    super();
    FakeRecognition.last = this;
  }

  starts = 0;

  start() {
    this.starts += 1;
    this.dispatchEvent(new Event("start"));
  }

  stop() {
    this.dispatchEvent(new Event("end"));
  }

  abort() {}

  emit(resultIndex: number, results: Result[]) {
    const event = new Event("result");
    Object.assign(event, {
      resultIndex,
      results: results.map(([transcript, isFinal]) =>
        Object.assign([{ transcript, confidence: 1 }], { isFinal }),
      ),
    });
    this.dispatchEvent(event);
  }
}

const recent: string[] = [];
const toasts: string[] = [];

const track = { readyState: "live", stop() {} };
Object.defineProperty(globalThis, "window", {
  value: {
    SpeechRecognition: FakeRecognition,
    setTimeout,
    clearTimeout,
  },
  configurable: true,
  writable: true,
});
Object.defineProperty(globalThis, "navigator", {
  value: {
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [track],
        getAudioTracks: () => [track],
      }),
    },
  },
  configurable: true,
  writable: true,
});

const { StudioWebSpeechDictationAdapter } = loadWithStubs<{
  StudioWebSpeechDictationAdapter: new () => {
    listen(): {
      stop(): Promise<void>;
      pause(): void;
      resume(): void;
      onSpeech(callback: (result: { transcript: string }) => void): void;
    };
  };
}>(
  new URL(
    "../src/features/chat/adapters/studio-web-speech-dictation-adapter.ts",
    import.meta.url,
  ),
  {
    "@/features/microphone": { ensureMicrophonePermission: async () => true },
    "@/features/library/audio-playback": { pausePlayback() {} },
    "@/features/settings/stores/settings-dialog-store": {
      useSettingsDialogStore: { getState: () => ({ openDialog() {} }) },
    },
    "@/features/settings/stores/voice-settings-store": {
      applyDictationDictionary: (text: string) => text,
      recordRecentDictation: (text: string) => recent.push(text),
      resolveDictationLanguage: () => "en-US",
      useVoiceSettingsStore: { getState: () => ({ micDeviceId: "default" }) },
    },
    "@/lib/api-base": { isTauri: false },
    sonner: {
      toast: {
        error: (message: string) => toasts.push(message),
        info: (message: string) => toasts.push(message),
        warning: (message: string) => toasts.push(message),
      },
    },
    "@/i18n": { translate: (key: string) => key },
    "./dictation-progress": dictationProgress,
    "../stores/chat-runtime-store": {
      useChatRuntimeStore: { getState: () => ({ activeThreadId: "chat-1" }) },
    },
    "./dictation-level": { startDictationLevelMeter: () => () => {} },
    "./dictation-outcome": dictationOutcome,
  },
);

async function dictate(events: [number, Result[]][]) {
  recent.length = 0;
  const session = new StudioWebSpeechDictationAdapter().listen();
  const spoken: string[] = [];
  session.onSpeech(({ transcript }) => spoken.push(transcript));
  await new Promise((resolve) => setImmediate(resolve));
  const recognition = FakeRecognition.last;
  assert.ok(recognition);
  for (const [resultIndex, results] of events) {
    recognition.emit(resultIndex, results);
  }
  await session.stop();
  return { spoken, recent: [...recent] };
}

test("a split interim merged into one final result is not repeated on stop", async () => {
  const { spoken, recent } = await dictate([
    [
      0,
      [
        ["what is the capital of", false],
        [" France", false],
      ],
    ],
    [0, [["what is the capital of France", false]]],
    [0, [["what is the capital of France", true]]],
  ]);

  assert.deepEqual(spoken, ["what is the capital of France"]);
  assert.deepEqual(recent, ["what is the capital of France"]);
});

test("a merge after an earlier final utterance keeps both utterances once", async () => {
  const { spoken } = await dictate([
    [0, [["hello there", true]]],
    [
      1,
      [
        ["hello there", true],
        ["book a table for", false],
        [" four", false],
      ],
    ],
    [
      1,
      [
        ["hello there", true],
        ["book a table for four", true],
      ],
    ],
  ]);

  assert.deepEqual(spoken, ["hello there book a table for four"]);
});

test("interim text still left at stop is kept once", async () => {
  const { spoken } = await dictate([
    [
      0,
      [
        ["what is the capital of", false],
        [" France", false],
      ],
    ],
  ]);

  assert.deepEqual(spoken, ["what is the capital of France"]);
});

test("silence is explained rather than reported as a failure", async () => {
  toasts.length = 0;
  const session = new StudioWebSpeechDictationAdapter().listen();
  await new Promise((resolve) => setImmediate(resolve));
  FakeRecognition.last?.dispatchEvent(
    Object.assign(new Event("error"), { error: "no-speech" }),
  );
  await session.stop();
  assert.deepEqual(toasts, ["settings.voice.dictation.noSpeech"]);
});

test("a pause does not end the session, and text from both sides is kept", async () => {
  recent.length = 0;
  const session = new StudioWebSpeechDictationAdapter().listen();
  const wait = () => new Promise((resolve) => setImmediate(resolve));
  await wait();
  FakeRecognition.last?.emit(0, [["before", false]]);
  session.pause();
  await wait();
  assert.deepEqual(recent, []);
  session.resume();
  await wait();
  FakeRecognition.last?.emit(0, [["after", true]]);
  await session.stop();
  assert.deepEqual(recent, ["before after"]);
});

test("stopping while the microphone reopens does not listen again", async () => {
  const session = new StudioWebSpeechDictationAdapter().listen();
  const wait = () => new Promise((resolve) => setImmediate(resolve));
  await wait();
  const recognition = FakeRecognition.last;
  assert.ok(recognition);
  session.pause();
  recognition.stop = () => {};
  session.resume();
  const stopped = session.stop();
  await wait();
  assert.equal(recognition.starts, 1);
  await stopped;
});
