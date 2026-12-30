// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as audioUtils from "../src/lib/audio-utils.ts";
import {
  recordingProgress,
  recordingTranscriptTarget,
  setRecordingTranscriptTarget,
  transcriptFileName,
} from "../src/features/chat/utils/recording-transcript.ts";
import * as recordingTranscript from "../src/features/chat/utils/recording-transcript.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type ToastOptions = { action?: { label: string; onClick: () => void } };

function loadAdapter(model: { hasAudioInput: boolean; name?: string }, id = "main") {
  const toasts: { message: string; options: ToastOptions }[] = [];
  const module = loadWithStubs<{
    AudioAttachmentAdapter: new (getThreadId: () => string) => {
      add: (input: { file: File }) => Promise<{ name: string }>;
    };
  }>(
    new URL("../src/features/chat/audio-attachment-adapter.ts", import.meta.url),
    {
      "@/features/characters/answering-model": { characterModelAnswers: () => false },
      "@/lib/audio-utils": audioUtils,
      "@/i18n": { translate: (key: string) => key },
      sonner: {
        toast: {
          error: (message: string, options: ToastOptions) =>
            toasts.push({ message, options }),
        },
      },
      "./adapters/mic-clip-state": { micClipRecording: () => false },
      "./lib/external-model-label": { externalModelLabel: () => null },
      "./stores/chat-runtime-store": {
        useChatRuntimeStore: {
          getState: () => ({
            params: { checkpoint: "m" },
            models: [{ id: "m", ...model }],
            modelLoading: false,
            pendingAudioBase64: null,
          }),
        },
      },
      "./utils/recording-transcript": recordingTranscript,
    },
  );
  return { adapter: new module.AudioAttachmentAdapter(() => id), toasts };
}

const audio = (bytes: number) =>
  new File([new Uint8Array(bytes)], "meeting.mp3", { type: "audio/mpeg" });

function withAudioDuration(seconds: number, run: () => Promise<void>) {
  const globals = globalThis as { Audio?: unknown };
  const before = globals.Audio;
  globals.Audio = class {
    duration = seconds;
    onloadedmetadata: (() => void) | null = null;
    removeAttribute() {}
    set src(_url: string) {
      queueMicrotask(() => this.onloadedmetadata?.());
    }
  };
  return run().finally(() => {
    globals.Audio = before;
  });
}

test("recording actions stay with their own composer in either mount order", async () => {
  for (const order of [["main", "side"], ["side", "main"]]) {
    const opened: string[] = [];
    const [first, second] = order;
    const releaseFirst = setRecordingTranscriptTarget(() => opened.push(first), first);
    const releaseSecond = setRecordingTranscriptTarget(() => opened.push(second), second);
    try {
      const a = loadAdapter({ hasAudioInput: false }, first);
      const b = loadAdapter({ hasAudioInput: true }, second);
      await assert.rejects(a.adapter.add({ file: audio(10) }));
      await assert.rejects(b.adapter.add({ file: audio(audioUtils.MAX_AUDIO_SIZE + 1) }));
      a.toasts[0].options.action?.onClick();
      b.toasts[0].options.action?.onClick();
      assert.deepEqual(opened, order);
      releaseSecond();
      await assert.rejects(a.adapter.add({ file: audio(10) }));
      a.toasts[1].options.action?.onClick();
      b.toasts[0].options.action?.onClick();
      assert.deepEqual(opened, [...order, first]);
    } finally {
      releaseFirst();
      releaseSecond();
    }
  }
});

test("a delayed duration check and a stale action cannot open a replacement draft", () =>
  withAudioDuration(3600, async () => {
    const opened: File[] = [];
    const open = (file: File) => opened.push(file);
    const old = setRecordingTranscriptTarget(open, "main");
    const { adapter, toasts } = loadAdapter({ hasAudioInput: true });
    const pending = adapter.add({ file: audio(10_000_000) });
    const current = setRecordingTranscriptTarget(open, "main");
    old();
    try {
      await assert.rejects(pending, /longer than 30 minutes/);
      toasts[0].options.action?.onClick();
      assert.deepEqual(opened, []);
      const file = audio(10_000_000);
      await assert.rejects(adapter.add({ file }), /longer than 30 minutes/);
      toasts[1].options.action?.onClick();
      assert.deepEqual(opened, [file]);
    } finally {
      current();
    }
  }));

test("a recording over the size limit offers its transcript", async () => {
  const opened: File[] = [];
  const release = setRecordingTranscriptTarget((file) => opened.push(file), "main");
  const { adapter, toasts } = loadAdapter({ hasAudioInput: true });
  const file = audio(audioUtils.MAX_AUDIO_SIZE + 1);
  await assert.rejects(adapter.add({ file }), /exceeds 25MB limit/);
  toasts[0].options.action?.onClick();
  assert.deepEqual(opened, [file]);
  release();
  assert.equal(recordingTranscriptTarget("main"), null);
});

test("a small file longer than 30 minutes is refused before it is sent", () =>
  withAudioDuration(3600, async () => {
    const release = setRecordingTranscriptTarget(() => {}, "main");
    const { adapter, toasts } = loadAdapter({ hasAudioInput: true });
    await assert.rejects(adapter.add({ file: audio(10 * 1024 * 1024) }), /longer than 30 minutes/);
    assert.ok(toasts[0].options.action);
    await assert.rejects(adapter.add({ file: audio(1_500_000) }), /longer than 30 minutes/);
    const next = await withShort(() => adapter.add({ file: audio(24 * 1024 * 1024) }));
    assert.equal(next.name, "meeting.mp3");
    release();
  }));

async function withShort<T>(run: () => Promise<T>): Promise<T> {
  let value: T | undefined;
  await withAudioDuration(60, async () => {
    value = await run();
  });
  return value as T;
}

test("a model without audio input offers the transcript, and none without a composer", async () => {
  const release = setRecordingTranscriptTarget(() => {}, "main");
  const { adapter, toasts } = loadAdapter({ hasAudioInput: false, name: "Qwen3" });
  await assert.rejects(adapter.add({ file: audio(10) }), /Qwen3 cannot accept audio/);
  release();
  await assert.rejects(adapter.add({ file: audio(10) }), /Qwen3 cannot accept audio/);
  assert.ok(toasts[0].options.action);
  assert.equal(toasts[1].options.action, undefined);
});

test("a clip within the limits still attaches", async () => {
  const { adapter, toasts } = loadAdapter({ hasAudioInput: true });
  assert.equal((await adapter.add({ file: audio(1024) })).name, "meeting.mp3");
  assert.deepEqual(toasts, []);
});

test("progress and time left come from the audio already processed", () => {
  assert.equal(recordingProgress({}, 1000), null);
  assert.deepEqual(recordingProgress({ processed_seconds: 0, duration: 3600 }, 0), {
    percent: 0,
    minutesLeft: null,
  });
  assert.deepEqual(
    recordingProgress({ processed_seconds: 900, duration: 3600 }, 120_000),
    { percent: 25, minutesLeft: 6 },
  );
  assert.deepEqual(
    recordingProgress({ processed_seconds: 3600, duration: 3600 }, 480_000),
    { percent: 99, minutesLeft: 1 },
  );
});

test("the transcript is named after the recording", () => {
  assert.equal(transcriptFileName("team.meeting.mp3"), "team.meeting transcript.txt");
  assert.equal(transcriptFileName(".mp3"), "recording transcript.txt");
});
