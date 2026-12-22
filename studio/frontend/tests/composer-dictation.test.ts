// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createDictationProgress } from "../src/features/chat/adapters/dictation-progress.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";

installLocalStorageFake();
const { composerDraftKey, latestDraft, publishDraft, writeComposerDraft } =
  await import("../src/features/chat/utils/composer-draft.ts");
const {
  bindDictation,
  dictationFor,
  leaveDictation,
  recordingChats,
  returnToDictation,
  setDictationComposer,
} = await import("../src/features/chat/utils/composer-dictation.ts");

type Say = (result: { transcript: string; isFinal: boolean }) => void;

function fakeSession() {
  const speech: Say[] = [];
  const ends: (() => void)[] = [];
  const calls: string[] = [];
  const progress = createDictationProgress();
  const session = {
    progress,
    resume: () => calls.push("resume"),
    stop: async () => calls.push("stop"),
    onSpeech: (callback: Say) => speech.push(callback),
    onEnd: (callback: () => void) => ends.push(callback),
  } as unknown as Parameters<typeof leaveDictation>[0];
  return {
    session,
    progress,
    calls,
    say: (transcript: string) => {
      for (const callback of speech) callback({ transcript, isFinal: true });
    },
    end: () => {
      progress.setPhase("ended");
      for (const callback of ends) callback();
    },
  };
}

test("text spoken in a chat the user left lands in that chat's draft, once", () => {
  const draftKey = composerDraftKey("chat-a");
  writeComposerDraft(draftKey, "Before");
  const { session, say } = fakeSession();
  leaveDictation(session, { composerId: "a", draftKey });
  leaveDictation(session, { composerId: "a", draftKey });
  say("after");
  assert.equal(latestDraft(draftKey), "Before after");
});

test("a draft shared by all chats is published as well as saved", () => {
  const draftKey = composerDraftKey("", true);
  publishDraft("Shared", Symbol("test"));
  const { session, say } = fakeSession();
  leaveDictation(session, { composerId: "a", draftKey });
  say("text");
  assert.equal(latestDraft(draftKey), "Shared text");
});

for (const [id, expected] of [
  ["a", []],
  ["b", ["hello"]],
] as const) {
  test(`composer ${id} back on the draft of a shows the text once`, () => {
    const draftKey = composerDraftKey("chat-c");
    const shown: string[] = [];
    const unmount = setDictationComposer({
      id,
      draftKey: () => draftKey,
      append: (text) => shown.push(text),
    });
    const { session, say } = fakeSession();
    leaveDictation(session, { composerId: "a", draftKey });
    say("hello");
    assert.deepEqual(shown, expected);
    assert.equal(latestDraft(draftKey), "");
    unmount();
  });
}

test("the sidebar marks a recording chat, and only that chat resumes it", () => {
  const { session, progress, calls, end } = fakeSession();
  bindDictation("m", session, "chat-m");
  assert.deepEqual([...recordingChats()], [["chat-m", "recording"]]);
  progress.setPhase("paused");
  assert.deepEqual([...recordingChats()], [["chat-m", "paused"]]);
  returnToDictation("other", false);
  assert.deepEqual(calls, []);
  returnToDictation("m", false);
  assert.deepEqual(calls, ["resume"]);
  end();
  assert.equal(recordingChats().size, 0);
  assert.equal(dictationFor("m"), undefined);
});

test("a new chat reopened as another composer finishes the paused recording", () => {
  const { session, progress, calls, end } = fakeSession();
  bindDictation("old", session);
  progress.setPhase("paused");
  returnToDictation("next", true);
  assert.deepEqual(calls, ["stop"]);
  end();
});

test("time away does not count as recorded", () => {
  let now = 1000;
  const progress = createDictationProgress(() => now);
  progress.start();
  now = 3000;
  progress.setPhase("paused");
  now = 60_000;
  progress.resume();
  progress.start();
  assert.equal(now - (progress.get().startedAt ?? 0), 2000);
  progress.setPhase("ended");
});
