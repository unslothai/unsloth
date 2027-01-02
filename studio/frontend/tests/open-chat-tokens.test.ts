// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./store-settings-resolver.mjs", import.meta.url);
const { openChatTokens, useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
type State = Parameters<typeof openChatTokens>[0];

const usage = (totalTokens: number, more = {}) => ({ totalTokens, ...more });
const state = {
  activeThreadId: "a",
  contextUsageByThreadId: {
    a: usage(900, { contextTokens: 700, recountedTokens: 650.2 }),
    b: usage(200_000),
  },
} as unknown as State;

test("a load names the tokens of the open chat, and none for an empty one", () => {
  assert.equal(openChatTokens(state), 651);
  assert.equal(openChatTokens({ ...state, activeThreadId: "new" }), undefined);
  assert.equal(openChatTokens({ ...state, activeThreadId: null }), undefined);
});

test("compare names the longer of its two chats", () => {
  assert.equal(openChatTokens(state, ["a", "b"]), 200_000);
  assert.equal(openChatTokens(state, [undefined, "a"]), 651);
});

test("the count survives an unload that keeps the chat runs", () => {
  useChatRuntimeStore.setState(state);
  useChatRuntimeStore.getState().clearCheckpoint({ preserveChatRuns: true });
  assert.equal(openChatTokens(useChatRuntimeStore.getState()), 651);
});
