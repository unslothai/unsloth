// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  adoptSideChats,
  bindSideChatTab,
  closedSideChats,
  forgetSideChats,
  saveSideChat,
  sideChatTitle,
  storedSideChats,
  useSideChatHistory,
} from "../src/features/chat/stores/side-chat-history.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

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
  assert.match(side, /session\.id === open\[tabId\] && session\.chat === chatRef\.current/);
  assert.match(side, /<ReopenSideChats tabId=\{tabId\} chat=\{chat\} \/>/);
  assert.match(side, /onChatAdopted\(adoptSideChats\);/);
});

test("a temporary chat's side chats stay in memory and never reach storage", () => {
  reset();
  saveSideChat({ id: "t1", chat: "single:temp", title: "t", updatedAt: 1, repo: {}, temporary: true });
  save("k1", "single:kept");
  bindSideChatTab("tab1", "t1");
  bindSideChatTab("tab2", "k1");
  assert.deepEqual(closed("single:temp"), []);
  const stored = storedSideChats(useSideChatHistory.getState());
  assert.deepEqual(stored.sessions.map((session) => session.id), ["k1"]);
  // Tab bindings never reach localStorage: a new window restores no tabs to release them.
  assert.equal("open" in stored, false);
});

test("a side chat asked in a chat that turns temporary is taken back out of storage, and never put back", () => {
  reset();
  save("n1", "new:x");
  saveSideChat({ id: "n1", chat: "new:x", title: "n1", updatedAt: 2, repo: { messages: [] }, temporary: true });
  assert.deepEqual(storedSideChats(useSideChatHistory.getState()).sessions, []);
  assert.deepEqual(closed("new:x"), ["n1"]);
  const side = readSrc("features/chat/components/side-chat.tsx");
  assert.match(side, /if \(temporary \|\| !state\.incognito \|\| !shown\(\) \|\| mainThreadMessages\(\)\.length > 0\) return;\s*temporary = true;/);
  assert.doesNotMatch(side, /temporary = (false|state\.incognito)/);
  // Its words stay out of the tab's saved title as well.
  assert.match(side, /const title = temporary \? "" : threadTitle\(/);
});

test("an earlier side chat says how long ago it was, and nothing within its first minute", async () => {
  registerBundlerResolver();
  const { timeAgo } = await import("../src/features/chat/lib/time-ago.ts");
  const now = 1_000 * 86_400_000;
  assert.equal(timeAgo("en", now - 5_000, now), "");
  assert.equal(timeAgo("en", now - 5 * 60_000, now), "5 min. ago");
  assert.equal(timeAgo("en", now - 3 * 3_600_000, now), "3 hr. ago");
  assert.equal(timeAgo("en", now - 49 * 3_600_000, now), "2 days ago");
});
