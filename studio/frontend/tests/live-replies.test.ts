// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { liveMarkOf, liveRepliesForRun, liveRequestFieldsFor } from "../src/features/chat/live/live-replies.ts";
import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();
const { studioBackupToConversations } = await import("../src/features/chat/utils/studio-backup-import.ts");

const RUN = { on: true, characterRun: null, deepResearchArmed: false, hasAudio: false };

test("character chats, armed Deep Research and an audio clip leave a run without live replies", () => {
  assert.deepEqual([liveRepliesForRun(RUN, false), liveRepliesForRun(RUN, true)], ["drawings", "pages"]);
  assert.equal(liveRepliesForRun({ ...RUN, characterRun: { assistant: true } }, true), "pages");
  for (const off of [{ on: false }, { deepResearchArmed: true }, { hasAudio: true }, { characterRun: { assistant: false } }]) {
    assert.equal(liveRepliesForRun({ ...RUN, ...off }, true), null);
  }
});

test("on Continue the old reply decides, whatever the switch says now", () => {
  for (const run of [RUN, { ...RUN, on: false }]) {
    assert.equal(liveRepliesForRun({ ...run, continued: {} }, true), null);
    assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "drawings" } }, true), "drawings");
    assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "pages" } }, true), "pages");
    assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "pages" } }, false), "drawings");
  }
});

test("pages are asked for only together with live replies, and with what they may load", () => {
  assert.deepEqual(liveRequestFieldsFor(null, true), {});
  assert.deepEqual(liveRequestFieldsFor("drawings", true), { live_replies: true });
  assert.deepEqual(liveRequestFieldsFor("pages", false), { live_replies: true, live_pages: "offline" });
  assert.deepEqual(liveRequestFieldsFor("pages", true), { live_replies: true, live_pages: "network" });
});

test("a restored backup can't vouch for its pages, and gives no reply a mark it never had", () => {
  const livePageProgress = { abc: { data: { score: "42" } } };
  const metadata = [{ liveReplies: "pages", livePageProgress }, { custom: { liveReplies: "pages" } }, { custom: {} }];
  const [chat] = studioBackupToConversations(
    {
      version: 1,
      threads: [{ id: "t", title: "Chat" }],
      messages: metadata.map((metadata, i) => ({ id: `m${i}`, threadId: "t", role: "assistant", content: "hi", createdAt: 1, metadata })),
    },
    "Untitled",
  );
  assert.deepEqual(chat.messages.map((message) => liveMarkOf(message.metadata)), ["drawings", "drawings", null]);
  assert.notEqual(chat.messages[0].id, "m0");
  assert.deepEqual(chat.messages[0].metadata?.livePageProgress, livePageProgress);
});
