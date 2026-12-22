// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

installLocalStorageFake();
const { composerDraftKey, latestDraft, publishDraft, writeComposerDraft } =
  await import("../src/features/chat/utils/composer-draft.ts");
const { bindDictation, dictationFor, leaveDictation, setDictationComposer } =
  await import("../src/features/chat/utils/composer-dictation.ts");

function fakeSession() {
  const speech: ((result: {
    transcript: string;
    isFinal?: boolean;
  }) => void)[] = [];
  const ends: (() => void)[] = [];
  return {
    onSpeech: (callback: (typeof speech)[number]) => {
      speech.push(callback);
      return () => {};
    },
    onEnd: (callback: () => void) => {
      ends.push(callback);
      return () => {};
    },
    say: (transcript: string) => {
      for (const callback of speech) callback({ transcript, isFinal: true });
    },
    end: () => {
      for (const callback of ends) callback();
    },
  };
}
type Session = Parameters<typeof leaveDictation>[0];

test("a chat keeps its session until it ends", () => {
  const session = fakeSession();
  bindDictation("a", session as unknown as Session);
  assert.equal(dictationFor("a"), session as unknown as Session);
  session.end();
  assert.equal(dictationFor("a"), undefined);
});

test("text spoken in a chat the user left lands in that chat's draft, once", () => {
  const draftKey = composerDraftKey("chat-a");
  writeComposerDraft(draftKey, "Before");
  const other: string[] = [];
  const unmount = setDictationComposer({
    id: "b",
    draftKey: () => composerDraftKey("chat-b"),
    append: (text) => other.push(text),
  });
  const session = fakeSession();
  const origin = { composerId: "a", draftKey };
  leaveDictation(session as unknown as Session, origin);
  leaveDictation(session as unknown as Session, origin);
  session.say("after");
  assert.equal(latestDraft(draftKey), "Before after");
  assert.deepEqual(other, []);
  unmount();
});

test("a composer back on that draft shows the text, unless the runtime already put it there", () => {
  const draftKey = composerDraftKey("chat-c");
  for (const [id, expected] of [
    ["c", []],
    ["new composer", ["hello"]],
  ] as const) {
    const shown: string[] = [];
    const unmount = setDictationComposer({
      id,
      draftKey: () => draftKey,
      append: (text) => shown.push(text),
    });
    const session = fakeSession();
    leaveDictation(session as unknown as Session, {
      composerId: "c",
      draftKey,
    });
    session.say("hello");
    assert.deepEqual(shown, expected);
    assert.equal(latestDraft(draftKey), "");
    unmount();
  }
});

test("a draft shared by all chats is published as well as saved", () => {
  const draftKey = composerDraftKey("", true);
  publishDraft("Shared", Symbol("test"));
  const session = fakeSession();
  leaveDictation(session as unknown as Session, { composerId: "a", draftKey });
  session.say("text");
  assert.equal(latestDraft(draftKey), "Shared text");
});
