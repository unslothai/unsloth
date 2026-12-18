// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  inHubAutoLoadChat,
  rekeyedHubAutoLoadChat,
  shownHubAutoLoadChat,
} from "../src/features/chat/utils/held-hub-auto-load.ts";

const drafts = { implicitKey: "single:implicit:n1", projectNonce: "p1" };
const savedA = shownHubAutoLoadChat({ mode: "single", threadId: "a" }, drafts);
const savedB = shownHubAutoLoadChat({ mode: "single", threadId: "b" }, drafts);
const bareDraft = shownHubAutoLoadChat({ mode: "single" }, drafts);

function shown(
  chat: ReturnType<typeof shownHubAutoLoadChat>,
  runtimeThreadId: string | null,
  extra: { active?: boolean; contextKey?: string } = {},
) {
  return {
    ...chat,
    runtimeThreadId,
    active: extra.active ?? true,
    contextKey: extra.contextKey ?? "",
  };
}

const pickInA = { ...savedA, contextKey: "single|a||" };
const pickInDraft = { ...bareDraft, contextKey: "single|__LOCALID_tmp||" };

test("names saved chats by thread and drafts by their route", () => {
  assert.deepEqual(savedA, { chatId: "thread:a", threadId: "a" });
  assert.deepEqual(bareDraft, { chatId: "single:implicit:n1", threadId: null });
  assert.deepEqual(
    shownHubAutoLoadChat({ mode: "single", newThreadNonce: "x" }, drafts),
    { chatId: "new:x", threadId: null },
  );
  assert.deepEqual(
    shownHubAutoLoadChat({ mode: "project", projectId: "proj" }, drafts),
    { chatId: "project:proj:p1", threadId: null },
  );
  assert.deepEqual(shownHubAutoLoadChat({ mode: "compare" }, drafts), {
    chatId: null,
    threadId: null,
  });
});

test("a hidden Chat holds the load", () => {
  assert.equal(
    inHubAutoLoadChat(pickInA, shown(savedA, "a", { active: false })),
    false,
  );
});

test("loads once both the route and the runtime are back on the saved chat", () => {
  assert.equal(inHubAutoLoadChat(pickInA, shown(savedA, "a")), true);
  // The runtime restores the open thread a render after Chat is shown again.
  assert.equal(inHubAutoLoadChat(pickInA, shown(savedA, null)), false);
});

test("never loads in another chat while the runtime still holds the picking one", () => {
  // Kept while a reply runs, or a download finishing just after chat B opened.
  assert.equal(inHubAutoLoadChat(pickInA, shown(savedB, "a")), false);
});

test("a project chat matches by thread whatever its context key", () => {
  assert.equal(
    inHubAutoLoadChat(
      { ...savedA, contextKey: "project|a||proj" },
      shown(savedA, "a", { contextKey: "single|a||" }),
    ),
    true,
  );
});

test("a pick on a blank chat loads when that draft is shown again", () => {
  // The draft's runtime thread is discarded on leaving; the route key stays.
  assert.equal(inHubAutoLoadChat(pickInDraft, shown(bareDraft, null)), true);
});

test("a pick on a blank chat never loads in a saved chat", () => {
  assert.equal(inHubAutoLoadChat(pickInDraft, shown(savedB, null)), false);
  assert.equal(inHubAutoLoadChat(pickInDraft, shown(savedB, "b")), false);
});

test("a pick follows its draft once the draft is saved", () => {
  const saved = new Map([[bareDraft.chatId as string, savedA]]);
  const rekeyed = {
    ...rekeyedHubAutoLoadChat(pickInDraft, saved),
    contextKey: pickInDraft.contextKey,
  };
  assert.equal(inHubAutoLoadChat(rekeyed, shown(savedA, "a")), true);
  assert.equal(inHubAutoLoadChat(rekeyed, shown(bareDraft, null)), false);
  assert.deepEqual(rekeyedHubAutoLoadChat(pickInA, saved), pickInA);
});

test("a view that names no chat falls back to the context key", () => {
  const pick = { chatId: null, threadId: null, contextKey: "compare|||" };
  const compare = shownHubAutoLoadChat({ mode: "compare" }, drafts);
  assert.equal(
    inHubAutoLoadChat(pick, shown(compare, null, { contextKey: "compare|||" })),
    true,
  );
  assert.equal(
    inHubAutoLoadChat(pick, shown(compare, null, { contextKey: "other" })),
    false,
  );
});
