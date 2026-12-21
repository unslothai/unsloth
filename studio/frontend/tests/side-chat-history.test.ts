// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { ExportedMessageRepository } from "@assistant-ui/core";
import { MessageRepository } from "@assistant-ui/core/internal";

import {
  adoptSideChats,
  bindSideChatTab,
  closedSideChats,
  forgetSideChats,
  loadSideChatHistory,
  saveSideChat,
  sideChatTitle,
  storedSideChats,
  useSideChatHistory,
} from "../src/features/chat/stores/side-chat-history.ts";
import { readSrc } from "./helpers/kit.ts";

const reset = () => useSideChatHistory.setState({ sessions: [], open: {} });
const save = (id: string, chat: string, at = Date.now()) => saveSideChat({ id, chat, title: id, updatedAt: at, repo: { messages: [] } });
const closed = (chat: string) => closedSideChats(useSideChatHistory.getState(), chat).map((session) => session.id);

test("a chat's side chats are only ever offered in that chat, newest first", () => {
  reset();
  save("a1", "single:a");
  save("b1", "single:b");
  save("a2", "single:a");
  assert.deepEqual(closed("single:a"), ["a2", "a1"]);
  assert.deepEqual(closed("single:b"), ["b1"]);
  assert.deepEqual(closed("new:fresh"), []);
});

test("the side chat a tab shows is not offered to reopen until the tab lets it go", () => {
  reset();
  save("a1", "single:a");
  bindSideChatTab("tab1", "a1");
  assert.deepEqual(closed("single:a"), []);
  bindSideChatTab("tab1", null);
  assert.deepEqual(closed("single:a"), ["a1"]);
});

test("side chats follow a new chat to its saved id and go when it is deleted", () => {
  reset();
  save("n1", "new:x");
  adoptSideChats("new:x", "single:x");
  assert.deepEqual(closed("new:x"), []);
  assert.deepEqual(closed("single:x"), ["n1"]);
  forgetSideChats("single:x");
  assert.deepEqual(closed("single:x"), []);
});

test("each chat keeps its newest ten side chats", () => {
  reset();
  for (let index = 0; index < 12; index++) save(`s${index}`, "single:a");
  save("other", "single:b");
  assert.deepEqual(
    closed("single:a"),
    Array.from({ length: 10 }, (_, index) => `s${11 - index}`),
  );
  assert.deepEqual(closed("single:b"), ["other"]);
});

test("a restored tab continues from its saved head after reload", () => {
  reset();
  const repo = ExportedMessageRepository.fromArray([
    { role: "user", content: "first question" },
    { role: "assistant", content: "first answer" },
  ]);
  saveSideChat({ id: "s1", chat: "single:a", title: "first question", updatedAt: 1, repo });
  bindSideChatTab("tab1", "s1");
  const state = useSideChatHistory.getState();
  const sessions = JSON.parse(JSON.stringify(storedSideChats(state))).sessions;
  useSideChatHistory.setState({ sessions, open: { ...state.open } });

  const thread = new MessageRepository();
  thread.import(loadSideChatHistory("tab1", "single:a"));
  const next = ExportedMessageRepository.fromArray([{ role: "user", content: "follow-up" }]);
  thread.addOrUpdateMessage(thread.headId, next.messages[0]!.message);
  assert.deepEqual(thread.getMessages().map((m) => m.content), [
    [{ type: "text", text: "first question" }],
    [{ type: "text", text: "first answer" }],
    [{ type: "text", text: "follow-up" }],
  ]);
  assert.equal(useSideChatHistory.getState().open.tab1, "s1");
});

test("an unrelated or stale tab cannot load or overwrite another chat's history", () => {
  reset();
  save("s1", "single:a");
  bindSideChatTab("tab1", "s1");
  assert.deepEqual(loadSideChatHistory("tab2", "single:a").messages, []);
  assert.deepEqual(loadSideChatHistory("tab1", "single:b").messages, []);
  assert.equal(useSideChatHistory.getState().open.tab1, undefined);
  assert.deepEqual(closed("single:a"), ["s1"]);
});

test("a side chat is named after its first question", () => {
  assert.equal(
    sideChatTitle([
      { role: "assistant", content: [{ type: "text", text: "hi" }] },
      { role: "user", content: [{ type: "text", text: "  hello\nmore" }] },
    ]),
    "hello",
  );
  assert.equal(sideChatTitle([{ role: "user", content: [{ type: "text", text: "x".repeat(60) }] }]).length, 40);
});

test("the side chat tab saves as it changes, restores on reload and offers Reopen when empty", () => {
  const side = readSrc("features/chat/components/side-chat.tsx");
  assert.match(side, /<SideChatMemory tabId=\{tabId\} chat=\{chat\} \/>/);
  assert.match(readSrc("features/chat/runtime-provider.tsx"), /if \(side\) return side\.loadHistory\(\);/);
  assert.match(side, /<ReopenSideChats tabId=\{tabId\} chat=\{chat\} \/>/);
  assert.match(side, /onChatAdopted\(adoptSideChats\);/);
});

test("a temporary chat's side chats stay in memory and never reach storage", () => {
  reset();
  saveSideChat({ id: "t1", chat: "single:temp", title: "t", updatedAt: 1, repo: { messages: [] }, temporary: true });
  save("k1", "single:kept");
  bindSideChatTab("tab1", "t1");
  bindSideChatTab("tab2", "k1");
  assert.deepEqual(closed("single:temp"), []);
  const stored = storedSideChats(useSideChatHistory.getState());
  assert.deepEqual(stored.sessions.map((session) => session.id), ["k1"]);
  // Tab bindings never reach localStorage: a new window restores no tabs to release them.
  assert.equal("open" in stored, false);
});
