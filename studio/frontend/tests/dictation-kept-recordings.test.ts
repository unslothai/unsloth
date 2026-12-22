// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as outcome from "../src/features/chat/adapters/dictation-outcome.ts";
import * as progress from "../src/features/chat/adapters/dictation-progress.ts";
import { sttVocabularyHeader } from "../src/features/settings/stores/stt-vocabulary.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const toasts: { kind: string; message: string; options?: ToastOptions }[] = [];
type ToastOptions = {
  action?: { label: string; onClick: () => void };
  onDismiss?: () => void;
};
const recents: string[] = [];
const downloads: string[] = [];
const uploads: { size: number; vocabulary: string | undefined }[] = [];
let transcribe: (n: number) => Response = () => reply("hello");
let load: () => Response = () => new Response("{}");
let onFrame: (rms: number, now: number) => void = () => {};
let openMicrophone: () => Promise<unknown>;
let lost: (() => void)[] = [];

const reply = (text: string) => new Response(JSON.stringify({ text }));
const refuse = (status: number, detail: string) =>
  new Response(JSON.stringify({ detail }), { status });

class FakeRecorder {
  state = "inactive";
  mimeType = "audio/webm";
  private listeners: Record<string, ((event: unknown) => void)[]> = {};
  addEventListener(type: string, listener: (event: unknown) => void) {
    this.listeners[type] = [...(this.listeners[type] ?? []), listener];
  }
  start() {
    this.state = "recording";
  }
  stop() {
    this.state = "inactive";
    for (const listener of this.listeners.dataavailable ?? [])
      listener({ data: new Blob(["audio"]) });
    for (const listener of this.listeners.stop ?? [])
      listener(new Event("stop"));
  }
}

const microphone = async () => ({
  getTracks: () => [
    {
      stop() {},
      addEventListener: (_type: string, listener: () => void) =>
        lost.push(listener),
    },
  ],
});

Object.defineProperty(globalThis, "window", {
  value: { isSecureContext: true },
  configurable: true,
});
Object.defineProperty(globalThis, "MediaRecorder", {
  value: { isTypeSupported: () => true },
  configurable: true,
});
Object.defineProperty(globalThis, "navigator", {
  value: { mediaDevices: { getUserMedia: () => openMicrophone() } },
  configurable: true,
});

const show = (kind: string) => (message: string, options?: ToastOptions) => {
  toasts.push({ kind, message, options });
  return toasts.length;
};

const { StudioModelDictationAdapter } = loadWithStubs<{
  StudioModelDictationAdapter: new (options?: { chatId?: string | null }) => {
    listen(): {
      status: { type: string; reason?: string };
      progress: progress.DictationProgress;
      stop(): Promise<void>;
      cancel(): void;
      retry(): void;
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
      requestSttDownload: (model: string) => downloads.push(model),
    },
    "@/features/settings/stores/voice-settings-store": {
      AUDIO_CPP_STT_MODELS: new Set(),
      MTMD_STT_MODELS: new Set(["qwen3-asr-0.6b"]),
      applyDictationDictionary: (text: string) => text,
      isCuratedSttModel: () => true,
      isModelDictationLanguage: () => true,
      recordRecentDictation: (text: string) => recents.push(text),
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
      toast: {
        error: show("error"),
        info: show("info"),
        warning: show("warning"),
        dismiss() {},
      },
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
      isMissingDeviceError: () => false,
      onMicrophoneLost: (
        stream: {
          getTracks: () => {
            addEventListener: (t: string, l: () => void) => void;
          }[];
        },
        listener: () => void,
      ) => stream.getTracks()[0].addEventListener("ended", listener),
      resolveDictationChatId: () => "chat-1",
    },
  },
);

const flush = async () => {
  for (let i = 0; i < 12; i += 1)
    await new Promise((resolve) => setImmediate(resolve));
};

async function record(chatId?: null) {
  for (const list of [toasts, recents, downloads, uploads, lost])
    list.length = 0;
  const session = new StudioModelDictationAdapter({ chatId }).listen();
  const spoken: string[] = [];
  session.onSpeech(({ transcript }) => spoken.push(transcript));
  await flush();
  return { session, spoken };
}

test.beforeEach(() => {
  transcribe = () => reply("hello");
  load = () => new Response("{}");
  openMicrophone = microphone;
  lost = [];
});

test("a failed recording is kept, and a retry sends the same audio", async () => {
  transcribe = (n) => (n === 1 ? refuse(500, "server gone") : reply("hello"));
  const { session, spoken } = await record();
  void session.stop();
  await flush();
  assert.equal(session.progress.get().phase, "failed");
  assert.equal(session.status.type, "running");
  assert.equal(outcome.dictationFailed(), true);
  assert.deepEqual(spoken, []);
  session.retry();
  await flush();
  assert.deepEqual(spoken, ["hello"]);
  assert.equal(uploads[0].size, uploads[1].size);
  assert.equal(outcome.dictationFailed(), false);
  assert.equal(progress.dictationRecording(), false);
});

test("discarding a failure keeps the part that was transcribed", async () => {
  transcribe = (n) =>
    n === 1 ? reply("first part") : refuse(500, "server gone");
  const { session, spoken } = await record();
  onFrame(0.2, performance.now());
  onFrame(0.2, performance.now() + 60_000);
  await flush();
  void session.stop();
  await flush();
  assert.equal(session.progress.get().phase, "failed");
  session.cancel();
  assert.deepEqual(spoken, ["first part"]);
  assert.equal(session.status.type, "ended");
});

test("a surface without a recording bar gets Retry on the toast", async () => {
  transcribe = (n) => (n === 1 ? refuse(500, "server gone") : reply("hello"));
  const { session, spoken } = await record(null);
  void session.stop();
  await flush();
  const retry = toasts.find(
    (entry) => entry.options?.action?.label === "audioUploadRetry",
  );
  retry?.options?.action?.onClick();
  retry?.options?.onDismiss?.();
  await flush();
  assert.deepEqual(spoken, ["hello"]);
});

test("a model that will not load stops the recording but not its audio", async () => {
  load = () => refuse(500, "out of memory");
  const { session, spoken } = await record();
  await flush();
  assert.equal(session.status.type, "ended");
  assert.deepEqual(spoken, ["hello"]);
  assert.deepEqual(
    toasts.map(({ message }) => message),
    ["out of memory"],
  );
});

test("an unplugged microphone ends the recording and transcribes it", async () => {
  const { session, spoken } = await record();
  for (const listener of lost) listener();
  await flush();
  assert.deepEqual(spoken, ["hello"]);
  assert.equal(session.status.type, "ended");
  assert.equal(toasts[0].message, "micDisconnected");
});

test("silence says so, and custom spellings reach the model", async () => {
  transcribe = () => reply("");
  const { session, spoken } = await record();
  await session.stop();
  assert.deepEqual(spoken, []);
  assert.deepEqual(recents, []);
  assert.deepEqual(
    toasts.map(({ kind, message }) => [kind, message]),
    [["info", "noSpeech"]],
  );
  assert.equal(uploads[0].vocabulary, "Unsloth");
});

test("a blocked microphone is described and releases the recording state", async () => {
  openMicrophone = async () => {
    throw new DOMException("no", "NotAllowedError");
  };
  await record();
  assert.equal(toasts[0].message, "described: NotAllowedError");
  assert.equal(progress.dictationRecording(), false);
});
