// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  backInHubAutoLoadChat,
  hubAutoLoadOnComplete,
} from "../src/features/chat/utils/held-hub-auto-load.ts";

const chatA = { contextKey: "single|thread-a||", threadId: "thread-a" };
const shownA = {
  active: true,
  contextKey: "single|thread-a||",
  threadId: "thread-a",
  runtimeThreadId: "thread-a",
};

test("a download that finishes while Chat is hidden is held, not dropped", () => {
  assert.equal(
    hubAutoLoadOnComplete(chatA, { active: false, contextKey: "single|||" }),
    "hold",
  );
});

test("a download that finishes in view loads only in the chat that picked it", () => {
  assert.equal(
    hubAutoLoadOnComplete(chatA, {
      active: true,
      contextKey: chatA.contextKey,
    }),
    "load",
  );
  assert.equal(
    hubAutoLoadOnComplete(chatA, {
      active: true,
      contextKey: "single|thread-b||",
    }),
    "drop",
  );
});

test("the held load runs when the user is back in the chat that picked it", () => {
  assert.equal(backInHubAutoLoadChat(chatA, shownA), true);
  assert.equal(
    backInHubAutoLoadChat(chatA, { ...shownA, active: false }),
    false,
  );
});

test("waits while the runtime has not restored the chat yet", () => {
  // Chat clears its open thread while hidden and restores it a render after it is shown again.
  assert.equal(
    backInHubAutoLoadChat(chatA, {
      ...shownA,
      contextKey: "single|||",
      runtimeThreadId: null,
    }),
    false,
  );
});

test("does not load in another chat while the runtime still holds the picking chat", () => {
  // Leaving Chat while a reply runs keeps the runtime thread; the route already names chat B.
  assert.equal(
    backInHubAutoLoadChat(chatA, {
      active: true,
      contextKey: chatA.contextKey,
      threadId: "thread-b",
      runtimeThreadId: "thread-a",
    }),
    false,
  );
});

test("loads in a project chat reopened without its project in the context key", () => {
  const projectPick = {
    contextKey: "project|thread-a||proj-1",
    threadId: "thread-a",
  };
  assert.equal(backInHubAutoLoadChat(projectPick, shownA), true);
});

test("a pick made before the chat had a thread falls back to the context key", () => {
  const newChat = { contextKey: "single||nonce-1|", threadId: null };
  assert.equal(
    backInHubAutoLoadChat(newChat, {
      ...shownA,
      contextKey: "single||nonce-1|",
      threadId: null,
    }),
    true,
  );
  assert.equal(
    backInHubAutoLoadChat(newChat, {
      ...shownA,
      contextKey: "single||nonce-2|",
      threadId: null,
    }),
    false,
  );
});
