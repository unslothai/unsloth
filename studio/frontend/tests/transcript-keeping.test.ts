// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioSourceSelection } from "../src/features/audio/audio-run-request.ts";
import type { useTranscription } from "../src/features/audio/hooks/use-transcription.ts";
import * as model from "../src/features/audio/transcript-model.ts";
import type { TranscriptRecord } from "../src/features/audio/transcript-stream.ts";
import * as spokenWords from "../src/features/audio/transcript/spoken-words.ts";
import { open, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Hook = ReturnType<typeof useTranscription>;
type Content = { text: string };

Object.assign(globalThis, {
  window: {
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    confirm: () => assert.fail("asked"),
  },
});

const row = (
  id: string,
  text: string,
  more: Partial<TranscriptRecord> = {},
): TranscriptRecord => ({
  id,
  title: `${id}.wav`,
  text,
  model: "m",
  language: null,
  duration: 5,
  created_at: "2026-12-28T00:00:00Z",
  archived: false,
  ...more,
});
const recording: AudioSourceSelection = {
  kind: "input",
  id: "in1",
  name: "Talk.wav",
  durationS: 5,
  expiresAt: "2026-12-29T00:00:00Z",
};

async function page(
  answer: () => Promise<unknown> = async () => assert.fail("ran"),
) {
  const store = zustandCreate(() => ({
    source: null as AudioSourceSelection | null,
    vocabulary: "",
  }));
  const saves: { text: string; done: (ok: boolean) => Promise<void> }[] = [];
  const busyRef = { current: null as string | null };
  const { useTranscription: use } = loadWithStubs<{
    useTranscription: (host: unknown) => Hook;
  }>(
    new URL(
      "../src/features/audio/hooks/use-transcription.ts",
      import.meta.url,
    ),
    {
      react,
      "@/features/auth": { AUTH_SESSION_ENDING_EVENT: "ending" },
      "@/features/settings": {
        useVoiceSettingsStore: { getState: () => ({ sttDevice: "" }) },
      },
      "@/lib/api-base": { isTauri: false },
      "@/lib/copy-to-clipboard": {},
      "@/lib/toast": {
        toast: { error: () => undefined, info: () => undefined },
      },
      "../api": { AudioApiError: class extends Error {} },
      "../audio-run-request": {
        sourceRefOf: ({ id }: { id: string }) => ({ input_id: id }),
      },
      "../stores/audio-transcribe-store": { useAudioTranscribeStore: store },
      "../audio-page-policy": {},
      "../catalog": {},
      "../transcribe-api": {
        saveTranscriptContent: (id: string, { text }: Content) =>
          new Promise((yes, no) => {
            const done = async (ok: boolean) => {
              if (ok) yes(row(id, text));
              else no(new Error("The server is away."));
              await view.settle();
            };
            saves.push({ text, done });
          }),
        transcribeSourceWithProgress: answer,
      },
      "../transcript-download": {},
      "../transcript-export": { needsSavedTimings: () => false },
      "../transcript-draft": {
        readTranscriptDraft: () => null,
        transcriptDraftKey: () => "draft",
        writeTranscriptDraft: () => true,
      },
      "../transcript-model": model,
      "../transcript/spoken-words": spokenWords,
      "../transcript/transcript-document": { transcriptTitle: String },
      "../transcript/use-live-transcript": { useLiveTranscript: () => ({}) },
    },
  );
  let hook = {} as Hook;
  const view = open(() => {
    hook = use({
      activeRef: { current: true },
      busyRef,
      setBusy: (busy: string | null) => {
        busyRef.current = busy;
      },
      refreshSttStatus: async () => undefined,
    });
    return null;
  });
  await view.settle();
  const fix = async (index: number, typed: string) => {
    const spoken = spokenWords.spokenOf(hook.transcript, {
      segments: [],
      words: [],
      duration: 5,
    });
    hook.fixWord(spoken, index, typed);
    await view.settle();
  };
  const run = async (source: AudioSourceSelection) => {
    const done = hook.runTranscription(source, {
      language: "",
      timestamps: false,
      speakers: false,
      connection: { providerId: "p", modelId: "whisper-1" },
    });
    await view.settle();
    await done;
    await view.settle();
  };
  return { view, store, saves, fix, run, now: () => hook };
}

test("a change that could not be saved leaves the newer one, which carries it, alone", async () => {
  const { view, saves, fix, now } = await page();
  now().selectRecord(row("a", "one two three"));
  await view.settle();
  await fix(0, "ONE");
  await fix(2, "THREE");
  assert.deepEqual(
    saves.map(({ text }) => text),
    ["ONE two three"],
  );
  await saves[0].done(false);
  assert.equal(now().transcript, "ONE two THREE");
  await saves[1].done(true);
  assert.equal(now().transcript, "ONE two THREE");
  assert.equal(now().transcriptRecord?.text, "ONE two THREE");
});

test("when nothing gets through, what the server holds comes back", async () => {
  const { view, saves, fix, now } = await page();
  now().selectRecord(row("a", "one two three"));
  await view.settle();
  await fix(0, "ONE");
  await fix(1, "TWO");
  await fix(2, "THREE");
  await saves[0].done(true);
  await saves[1].done(false);
  await saves[2].done(false);
  assert.equal(now().transcript, "ONE two three");
  now().undoFix();
  await view.settle();
  assert.equal(now().transcript, "one two three");
  assert.equal(now().canUndoFix, false);
});

test("a failed change says nothing about the transcript opened since", async () => {
  const { view, saves, fix, now } = await page();
  now().selectRecord(row("a", "one two"));
  await view.settle();
  await fix(0, "ONE");
  now().selectRecord(row("b", "three four"));
  await view.settle();
  await saves[0].done(false);
  assert.equal(now().transcript, "three four");
  await fix(0, "THREE");
  await saves[1].done(false);
  assert.equal(now().transcript, "three four");
});

test("the recording of a saved transcript is not said to be gone a day later", async () => {
  const { store, run } = await page(async () => ({
    text: "Hello",
    model: "m",
    record: row("a", "Hello"),
  }));
  store.setState({ source: recording });
  await run(recording);
  assert.deepEqual(store.getState().source, { ...recording, expiresAt: null });
  const unsaved = await page(async () => ({
    text: "Hello",
    model: "m",
    record: null,
  }));
  unsaved.store.setState({ source: recording });
  await unsaved.run(recording);
  assert.equal(unsaved.store.getState().source, recording);
});

test("a clip sent here does not arrive under the last one's error", async () => {
  const { view, store, run, now } = await page(async () => {
    throw new Error("The model stopped.");
  });
  await run(recording);
  assert.equal(now().transcriptError, "The model stopped.");
  const clip: AudioSourceSelection = {
    kind: "clip",
    id: "c1",
    name: "A line",
    durationS: 2,
  };
  now().takeSource(clip);
  await view.settle();
  assert.deepEqual(
    [now().transcriptError, now().transcribedName, store.getState().source],
    [null, null, clip],
  );
  // A saved transcript is in the list: it makes room.
  now().selectRecord(row("a", "one two"));
  await view.settle();
  now().takeSource(clip);
  await view.settle();
  assert.deepEqual([now().transcript, now().transcriptRecord], ["", null]);
  // Words nobody saved stay, without a question.
  now().setTranscript("Heard live");
  await view.settle();
  now().takeSource(recording);
  await view.settle();
  assert.deepEqual(
    [now().transcript, store.getState().source],
    ["Heard live", recording],
  );
});
