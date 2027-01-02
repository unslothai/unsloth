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
  recordingMark,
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
  } as unknown as Parameters<typeof bindDictation>[1];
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

const own = composerDraftKey("chat-a");
const shared = composerDraftKey("", true);
for (const [name, draftKey, mounted, shown, draft] of [
  ["a chat the user left goes to its draft", own, null, [], "Before after"],
  ["all chats' shared draft is published", shared, null, [], "Before after"],
  ["the same composer is not repeated", own, "a", [], "Before"],
  ["a new composer on that draft is shown", own, "b", ["after"], "Before"],
] as const) {
  test(`text spoken in ${name}`, () => {
    writeComposerDraft(draftKey, "Before");
    if (draftKey === shared) publishDraft("Before", Symbol("test"));
    const added: string[] = [];
    const unmount = setDictationComposer({
      id: mounted ?? "elsewhere",
      draftKey: () => (mounted ? draftKey : composerDraftKey("chat-b")),
      append: (text) => added.push(text),
    });
    const { session, say, end } = fakeSession();
    bindDictation("a", session);
    leaveDictation("a", draftKey);
    leaveDictation("a", draftKey);
    say("after");
    assert.deepEqual(added, shown);
    assert.equal(latestDraft(draftKey), draft);
    unmount();
    end();
  });
}

test("text spoken in a chat shown again reaches it beside a side chat", () => {
  const added: string[] = [];
  const unmount = [["b", own], ["side", composerDraftKey("side")]].map(([id, draftKey]) =>
    setDictationComposer({ id, draftKey: () => draftKey, append: () => added.push(id) }),
  );
  const { session, say, end } = fakeSession();
  bindDictation("a", session);
  leaveDictation("a", own);
  say("after");
  assert.deepEqual(added, ["b"]);
  for (const release of unmount) release();
  end();
});

test("the sidebar marks a recording chat, and only that chat resumes it", () => {
  const { session, progress, calls, end } = fakeSession();
  bindDictation("m", session, "chat-m");
  assert.equal(recordingMark("chat-m"), "recording");
  assert.equal(recordingMark("other"), undefined);
  progress.setPhase("paused");
  assert.equal(recordingMark("chat-m"), "paused");
  returnToDictation("other", false);
  assert.deepEqual(calls, []);
  returnToDictation("m", false);
  assert.deepEqual(calls, ["resume"]);
  end();
  assert.equal(recordingMark("chat-m"), undefined);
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
