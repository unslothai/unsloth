// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as outcome from "../src/features/chat/adapters/dictation-outcome.ts";
import * as progress from "../src/features/chat/adapters/dictation-progress.ts";
import { sttVocabularyHeader } from "../src/features/settings/stores/stt-vocabulary.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type ToastOptions = {
  action?: { onClick: () => void };
  onDismiss?: () => void;
};
const toasts: { message: string; options?: ToastOptions }[] = [];
const uploads: { size: number; vocabulary: string | undefined }[] = [];
let transcribe: (n: number) => Response = () => reply("hello");
let load = () => new Response("{}");
let onFrame: (rms: number, now: number) => void;
let openMicrophone: () => Promise<unknown>;
let unplug: () => void;
let released = 0;

const reply = (text: string) => new Response(JSON.stringify({ text }));
const refuse = (detail: string) =>
  new Response(JSON.stringify({ detail }), { status: 500 });
const microphone = async () => ({
  getTracks: () => [{ stop: () => released++ }],
});
const blocked = async () => {
  throw new DOMException("no", "NotAllowedError");
};

class FakeRecorder extends EventTarget {
  state = "inactive";
  mimeType = "audio/webm";
  start() {
    this.state = "recording";
  }
  stop() {
    this.state = "inactive";
    const data = new Blob(["audio"]);
    this.dispatchEvent(Object.assign(new Event("dataavailable"), { data }));
    this.dispatchEvent(new Event("stop"));
  }
}

for (const [name, value] of Object.entries({
  window: { isSecureContext: true },
  MediaRecorder: { isTypeSupported: () => true },
  navigator: { mediaDevices: { getUserMedia() {} } },
}))
  Object.defineProperty(globalThis, name, { value, configurable: true });

const show = (message: string, options?: ToastOptions) =>
  toasts.push({ message, options });

const { StudioModelDictationAdapter } = loadWithStubs<{
  StudioModelDictationAdapter: new (options?: { chatId?: string | null }) => {
    listen(): {
      status: { type: string; reason?: string };
      progress: progress.DictationProgress;
      stop(): Promise<void>;
      cancel(): void;
      retry(): void;
      pause(): void;
      resume(): void;
      onSpeech(callback: (result: { transcript: string }) => void): void;
    };
  };
}>(
  new URL(
    "../src/features/chat/adapters/studio-model-dictation-adapter.ts",
    import.meta.url,
  ),
  {
    "@/lib/format-fastapi-error": {
      formatApiErrorBody: (body: { detail?: string } | null) => body?.detail,
    },
    "@/lib/model-lifecycle-events": {
      notifyModelLifecycle() {},
      withModelLoadNotice: (_k: string, _m: string, run: () => unknown) =>
        run(),
    },
    "../../audio/audio-cpp-catalog": { isAudioCppFolderId: () => false },
    "@/features/auth": {
      authFetch: async (url: string, init: RequestInit) => {
        if (url.includes("/stt/load")) return load();
        uploads.push({
          size: (init.body as Blob).size,
          vocabulary: (init.headers as Record<string, string>)[
            "X-Unsloth-Vocabulary"
          ],
        });
        return transcribe(uploads.length);
      },
    },
    "@/features/hub/inventory/api": {},
    "@/features/hub/lib/hub-token-header": {},
    "@/features/hub/stores/hf-token-store": {},
    "@/features/settings/stores/settings-dialog-store": {
      useSettingsDialogStore: { getState: () => ({ openDialog() {} }) },
    },
    "@/features/settings/stores/stt-download-prompt-store": {
      requestSttDownload() {},
    },
    "@/features/settings/stores/voice-settings-store": {
      AUDIO_CPP_STT_MODELS: new Set(),
      MTMD_STT_MODELS: new Set(["qwen3-asr-0.6b"]),
      applyDictationDictionary: (text: string) => text,
      isCuratedSttModel: () => true,
      isModelDictationLanguage: () => true,
      recordRecentDictation() {},
      resolveModelDictationLanguage: () => "en",
      sttContextBody: () => ({}),
      sttModelVariant: () => null,
      sttVocabularyHeader,
      useVoiceSettingsStore: {
        getState: () => ({
          dictationEngine: "model",
          sttModel: "qwen3-asr-0.6b",
          dictationLanguage: "auto",
          dictionary: ["Unsloth"],
          micDeviceId: "default",
          sttDevice: "auto",
        }),
      },
    },
    "@/i18n": { translate: (key: string) => key.split(".").at(-1) },
    sonner: {
      toast: { error: show, info: show, warning: show, dismiss() {} },
    },
    "../../hub/lib/abort-signals": {},
    "../api/providers-api": {},
    "../external-providers": {},
    "../stores/external-providers-store": {},
    "./dictation-level": {
      startDictationLevelMeter: (_stream: unknown, frame: typeof onFrame) => {
        onFrame = frame;
        return () => {};
      },
    },
    "./dictation-outcome": outcome,
    "./dictation-progress": progress,
    "./pcm-recorder": { createAudioRecorder: () => new FakeRecorder() },
    "./stt-errors": {
      SttModelNotDownloadedError: class NotDownloaded extends Error {},
      sttRequestError: (_status: number, detail: string) => new Error(detail),
    },
    "./studio-web-speech-dictation-adapter": {
      describeMediaError: (error: Error) => `described: ${error.name}`,
      openDictationMicrophone: () => openMicrophone(),
      onMicrophoneLost: (_stream: unknown, listener: () => void) => {
        unplug = listener;
      },
      resolveDictationChatId: () => "chat-1",
    },
  },
);

const flush = async () => {
  for (let i = 0; i < 12; i += 1)
    await new Promise((resolve) => setImmediate(resolve));
};

async function record(chatId?: null) {
  const session = new StudioModelDictationAdapter({ chatId }).listen();
  const spoken: string[] = [];
  session.onSpeech(({ transcript }) => spoken.push(transcript));
  await flush();
  return { session, spoken };
}

test.beforeEach(() => {
  toasts.length = 0;
  uploads.length = 0;
  released = 0;
  transcribe = () => reply("hello");
  load = () => new Response("{}");
  openMicrophone = microphone;
});

for (const chatId of [undefined, null]) {
  test(`a failed recording is retried from the ${chatId === null ? "toast" : "bar"} with the same audio`, async () => {
    transcribe = (n) => (n === 1 ? refuse("server gone") : reply("hello"));
    const { session, spoken } = await record(chatId);
    void session.stop();
    await flush();
    assert.equal(session.progress.get().phase, "failed");
    assert.equal(outcome.dictationFailed(), true);
    assert.deepEqual(spoken, []);
    if (chatId === null) {
      const { options } = toasts.at(-1) ?? {};
      options?.action?.onClick();
      options?.onDismiss?.();
    } else session.retry();
    await flush();
    assert.deepEqual(spoken, ["hello"]);
    assert.equal(uploads[0].size, uploads[1].size);
    assert.equal(outcome.dictationFailed(), false);
  });
}

test("discarding a failure keeps the part that was transcribed", async () => {
  transcribe = (n) => (n === 1 ? reply("first part") : refuse("server gone"));
  const { session, spoken } = await record();
  onFrame(0.2, performance.now());
  onFrame(0.2, performance.now() + 60_000);
  await flush();
  void session.stop();
  await flush();
  session.cancel();
  assert.deepEqual(spoken, ["first part"]);
  assert.equal(session.status.type, "ended");
});

for (const [name, message, interrupt] of [
  ["an unplugged microphone", "micDisconnected", () => unplug()],
  [
    "a microphone refused on return",
    "described: NotAllowedError",
    async (session: { pause(): void; resume(): void }) => {
      session.pause();
      await flush();
      openMicrophone = blocked;
      session.resume();
    },
  ],
  ["a model that will not load", "out of memory", null],
] as const) {
  test(`${name} ends the recording but keeps what was said`, async () => {
    if (!interrupt) load = () => refuse(message);
    const { session, spoken } = await record();
    await interrupt?.(session);
    await flush();
    assert.deepEqual(spoken, ["hello"]);
    assert.equal(session.status.type, "ended");
    assert.deepEqual(
      toasts.map((toast) => toast.message),
      [message],
    );
  });
}

test("silence says so, and custom spellings reach the model", async () => {
  transcribe = () => reply("");
  const { session, spoken } = await record();
  await session.stop();
  assert.deepEqual(spoken, []);
  assert.equal(toasts[0].message, "noSpeech");
  assert.equal(uploads[0].vocabulary, "Unsloth");
});

test("a blocked microphone is described and releases the recording state", async () => {
  openMicrophone = blocked;
  await record();
  assert.equal(toasts[0].message, "described: NotAllowedError");
  assert.equal(progress.dictationRecording(), false);
});

test("a pause releases the microphone, and resuming adds to what was said", async () => {
  transcribe = (n) => reply(n === 1 ? "before" : "after");
  const { session, spoken } = await record();
  session.pause();
  await flush();
  assert.equal(released, 1);
  assert.equal(progress.dictationRecording(), false);
  assert.deepEqual(spoken, []);
  session.resume();
  await flush();
  assert.equal(progress.dictationRecording(), true);
  await session.stop();
  assert.deepEqual(spoken, ["before after"]);
});

test("a microphone granted after the user left is let go", async () => {
  let grant: (stream: unknown) => void = () => {};
  openMicrophone = () =>
    new Promise((resolve) => {
      grant = resolve;
    });
  const { session } = await record();
  session.pause();
  grant(await microphone());
  await flush();
  assert.equal(released, 1);
  assert.equal(session.progress.get().startedAt, null);
  session.cancel();
});
