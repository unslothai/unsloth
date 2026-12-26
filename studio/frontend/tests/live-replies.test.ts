// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type LiveMark,
  liveMarkOf,
  liveRepliesForRun,
  liveRequestFieldsFor,
} from "../src/features/chat/live/live-replies.ts";
import {
  installLocalStorageFake,
  readSrc,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { studioBackupToConversations } = await import(
  "../src/features/chat/utils/studio-backup-import.ts"
);

const RUN = { on: true, characterRun: null, deepResearchArmed: false, hasAudio: false };

test("character chats, armed Deep Research and an audio clip leave a run without live replies", () => {
  for (const [pages, mark] of [[false, "drawings"], [true, "pages"]] as const) {
    assert.equal(liveRepliesForRun(RUN, pages), mark);
    assert.equal(liveRepliesForRun({ ...RUN, on: false }, pages), null);
    assert.equal(liveRepliesForRun({ ...RUN, deepResearchArmed: true }, pages), null);
    assert.equal(liveRepliesForRun({ ...RUN, hasAudio: true }, pages), null);
    assert.equal(liveRepliesForRun({ ...RUN, characterRun: { assistant: false } }, pages), null);
    assert.equal(liveRepliesForRun({ ...RUN, characterRun: { assistant: true } }, pages), mark);
  }
});

test("on Continue the old reply decides, whatever the switch says now", () => {
  for (const run of [RUN, { ...RUN, on: false }, { ...RUN, deepResearchArmed: true }]) {
    for (const pages of [false, true]) {
      assert.equal(liveRepliesForRun({ ...run, continued: {} }, pages), null);
      assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "drawings" } }, pages), "drawings");
    }
    assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "pages" } }, true), "pages");
    assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "pages" } }, false), "drawings");
  }
});

test("pages are asked for only together with live replies, and with what they may load", () => {
  for (const network of [false, true]) {
    assert.deepEqual(liveRequestFieldsFor(null, network), {});
    assert.deepEqual(liveRequestFieldsFor("drawings", network), { live_replies: true });
  }
  assert.deepEqual(liveRequestFieldsFor("pages", false), { live_replies: true, live_pages: "offline" });
  assert.deepEqual(liveRequestFieldsFor("pages", true), { live_replies: true, live_pages: "network" });
});

test("the mark is read at the top level and inside custom, and nothing else counts", () => {
  assert.equal(liveMarkOf({ liveReplies: "pages" }), "pages");
  assert.equal(liveMarkOf({ custom: { liveReplies: "drawings" } }), "drawings");
  for (const metadata of [undefined, null, {}, { liveReplies: true }, { custom: { liveReplies: "on" } }]) {
    assert.equal(liveMarkOf(metadata), null);
  }
});

test("a restored backup can't vouch for its pages, and gives no reply a mark it never had", () => {
  const reply = (id: string, metadata: Record<string, unknown>) => ({
    id,
    threadId: "t",
    role: "assistant",
    content: "hi",
    createdAt: 1,
    metadata,
  });
  const [chat] = studioBackupToConversations(
    {
      version: 1,
      threads: [{ id: "t", title: "Chat" }],
      messages: [
        reply("a", { liveReplies: "pages" }),
        reply("b", { custom: { liveReplies: "pages" } }),
        reply("c", { liveReplies: "drawings" }),
        reply("d", { custom: {} }),
      ],
    },
    "Untitled",
  );
  const marks = chat.messages.map((message) => liveMarkOf(message.metadata));
  assert.deepEqual(marks, ["drawings", "drawings", "drawings", null] satisfies (LiveMark | null)[]);
});

test("the request, the token count and all three saves of a reply carry one decision", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.equal(adapter.match(/\.\.\.liveRequestFields,/g)?.length, 2, "the external and the local body");
  assert.equal(adapter.match(/\.\.\.liveMarkCustom,/g)?.length, 3, "running, final and error metadata");
  assert.equal(adapter.match(/liveRepliesForRun\(\{/g)?.length, 2, "the run and the count");
  assert.match(adapter, /liveRequestFieldsFor\(liveMark, runtime\.allowArtifactNetworkAccess\)/);
  assert.match(adapter, /\.\.\.liveRequestFieldsFor\(live, runtimeState\.allowArtifactNetworkAccess\)/);
  assert.match(
    adapter,
    /deepResearchArmed:\s*runtimeState\.deepResearchEnabled &&\s*runtimeState\.supportsTools &&\s*!\(threadId && useResearchRunStore\.getState\(\)\.claimedThreadIds\[threadId\]\),/,
  );
});
