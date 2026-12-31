// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as composerTargets from "../src/features/chat/utils/composer-targets.ts";

const created: { engine: string; options: Record<string, unknown> }[] = [];
const calls: string[] = [];
let dictationEngine = "browser";
let modelHearsAudio = false;
const clip = new File([], "clip.wav");

function fakeAdapter(engine: string) {
  return class {
    static isSupported() {
      return true;
    }
    constructor(options: Record<string, unknown>) {
      created.push({ engine, options });
    }
    listen() {
      const id = created.length;
      return {
        onSpeechEnd() {},
        onEnd() {},
        cancel: () => calls.push(`cancel ${id}`),
        resume: () => calls.push(`resume ${id}`),
      };
    }
  };
}

const { StudioDictationAdapter, setMicAudioClipTarget } = loadWithStubs<{
  StudioDictationAdapter: new (options?: {
    chatId?: string | null;
    unlinkHistory?: boolean;
    language?: string;
    detectLanguage?: boolean;
    getThreadId?: () => string;
  }) => { listen(): { resume(): void } };
  setMicAudioClipTarget: (
    threadId: string,
    target: { add: (file: File) => unknown; attached: () => [] },
  ) => () => void;
}>(
  new URL(
    "../src/features/chat/adapters/studio-dictation-adapter.tsx",
    import.meta.url,
  ),
  {
    "@/features/settings/stores/stt-download-prompt-store": {
      requestSttDownload() {},
    },
    "@/features/settings/stores/voice-settings-store": {
      sttModelVariant: () => null,
      useVoiceSettingsStore: {
        getState: () => ({ dictationEngine, micTarget: "transcribe" }),
      },
    },
    "@/lib/toast": { toast: { error() {} } },
    "../voice/voice-loop-bridge": {
      getVoiceMode: () => "off",
      startVoiceListen: () => null,
    },
    "../stores/chat-runtime-store": {
      useChatRuntimeStore: {
        getState: () => ({ params: {}, models: [], modelLoading: false }),
      },
    },
    "../stores/external-providers-store": {
      useExternalProvidersStore: {
        getState: () => ({ providers: [] }),
      },
    },
    "@/lib/audio-utils": { maxAudioFilesFor: () => 0 },
    "../utils/composer-targets": composerTargets,
    "../utils/mic-target": {
      micClipRoom: () => 0,
      micSendsAudioToModel: () => modelHearsAudio,
    },
    "../utils/dictation-entry": {
      currentDictationEntryMode: () => "browser",
      insecureDictationGuidance: () => "",
    },
    "./studio-model-dictation-adapter": {
      StudioModelDictationAdapter: fakeAdapter("model"),
      fetchSttStatus: async () => null,
      sttEngineStatusFor: () => null,
      sttQuantDownloaded: () => false,
    },
    "../voice/active-speech": { stopActiveSpeech() {} },
    "./pcm-recorder": { PcmRecorder: { isSupported: () => true } },
    "./studio-audio-clip-adapter": {
      discardClipWhenModelChanges() {},
      listenForAudioClip: (add: (file: File) => unknown) => {
        add(clip);
        return { onSpeechEnd() {}, cancel() {} };
      },
    },
    "./studio-web-speech-dictation-adapter": {
      StudioWebSpeechDictationAdapter: fakeAdapter("browser"),
    },
  },
);

for (const engine of ["browser", "model"]) {
  test(`Side chat omits the ${engine} history link without disabling the recording bar`, () => {
    created.length = 0;
    dictationEngine = engine;
    new StudioDictationAdapter({ unlinkHistory: true }).listen();
    new StudioDictationAdapter().listen();
    new StudioDictationAdapter({ chatId: null }).listen();
    assert.deepEqual(created.map(({ options }) => options.chatId), [null, undefined, null]);
    if (engine === "model") {
      assert.deepEqual(created.map(({ options }) => options.hasRecordingBar), [true, true, false]);
    }
  });

  test(`a session language reaches the ${engine} dictation engine`, () => {
    created.length = 0;
    dictationEngine = engine;
    new StudioDictationAdapter({ chatId: null, language: "es-ES" }).listen();
    assert.equal(created.length, 1);
    assert.equal(created[0].engine, engine);
    assert.equal(created[0].options.language, "es-ES");
  });

  test(`without a session language the ${engine} engine keeps Voice settings`, () => {
    created.length = 0;
    dictationEngine = engine;
    new StudioDictationAdapter({ chatId: null }).listen();
    assert.equal(created[0].options.language, undefined);
  });
}

test("asked to detect the language, only a recording engine is told to", () => {
  created.length = 0;
  dictationEngine = "model";
  new StudioDictationAdapter({ chatId: null, detectLanguage: true }).listen();
  assert.equal(created[0].options.detectLanguage, true);
  created.length = 0;
  dictationEngine = "browser";
  new StudioDictationAdapter({ chatId: null, detectLanguage: true }).listen();
  assert.equal(created[0].options.detectLanguage, undefined);
});

test("a resumed recording is the live one, so only one microphone records", () => {
  const paused = new StudioDictationAdapter().listen();
  new StudioDictationAdapter().listen();
  calls.length = 0;
  paused.resume();
  assert.deepEqual(calls, [`cancel ${created.length}`, `resume ${created.length - 1}`]);
  calls.length = 0;
  new StudioDictationAdapter().listen();
  assert.deepEqual(calls, [`cancel ${created.length - 2}`]);
});

test("a voice message goes to the chat whose mic was used, also after a side chat closes", () => {
  modelHearsAudio = true;
  created.length = 0;
  const added: string[] = [];
  const target = (id: string) => ({ add: () => added.push(id), attached: () => [] as [] });
  const releaseMain = setMicAudioClipTarget("main", target("main"));
  const releaseSide = setMicAudioClipTarget("side", target("side"));
  const speak = (id: string) => new StudioDictationAdapter({ getThreadId: () => id }).listen();
  speak("main");
  speak("side");
  releaseSide();
  speak("main");
  assert.deepEqual(added, ["main", "side", "main"]);
  new StudioDictationAdapter({ chatId: null }).listen();
  releaseMain();
  speak("main");
  assert.equal(added.length, 3);
  assert.equal(created.length, 2);
  modelHearsAudio = false;
});

registerBundlerResolver();
installLocalStorageFake();
const { isModelDictationLanguage } = await import(
  "../src/features/settings/stores/voice-settings-store.ts"
);

test("the local engine takes a source language only when Whisper knows it", () => {
  assert.equal(isModelDictationLanguage("small", "es-ES"), true);
  assert.equal(isModelDictationLanguage("small", "fil"), true);
  assert.equal(isModelDictationLanguage("small", "ug"), false);
});
