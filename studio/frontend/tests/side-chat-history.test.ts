// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  adoptSideChats,
  bindSideChatTab,
  closedSideChats,
  forgetSideChats,
  mergeSideChats,
  releaseSideChatTab,
  restoreSideChatTab,
  saveSideChat,
  sideChatTitle,
  storedSideChats,
  tabSideChatTemporary,
  useSideChatHistory,
} from "../src/features/chat/stores/side-chat-history.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

const save = (id: string, chat: string, temporary = false) =>
  saveSideChat({ id, chat, title: id, updatedAt: 1, repo: { messages: [] }, ...(temporary ? { temporary } : {}) });
const closed = (chat: string) => closedSideChats(useSideChatHistory.getState(), chat).map((session) => session.id);
const stored = () => storedSideChats(useSideChatHistory.getState());

test.beforeEach(() => useSideChatHistory.setState({ sessions: [], open: {} }));

test("side chats are offered only in their own chat, newest first, up to ten, and not while a tab shows them", () => {
  for (let index = 0; index < 12; index++) save(`s${index}`, "single:a");
  save("other", "single:b");
  const newest = Array.from({ length: 10 }, (_, index) => `s${11 - index}`);
  assert.deepEqual(closed("single:a"), newest);
  assert.deepEqual(closed("single:b"), ["other"]);
  bindSideChatTab("tab1", "s11");
  assert.deepEqual(closed("single:a"), newest.slice(1));
  bindSideChatTab("tab1", null);
  assert.deepEqual(closed("single:a"), newest);
});

test("a reopened tab takes back its side chat, unless another tab shows it or it was left empty", () => {
  const bound = () => useSideChatHistory.getState().open;
  save("s1", "single:a");
  bindSideChatTab("tab1", "s1");
  releaseSideChatTab("tab1");
  restoreSideChatTab("tab2", "tab1");
  assert.deepEqual(bound(), { tab2: "s1" });
  restoreSideChatTab("tab3", "tab1");
  assert.deepEqual(bound(), { tab2: "s1" });
  // New side chat, then closed before a word was said.
  bindSideChatTab("tab2", null);
  releaseSideChatTab("tab2");
  restoreSideChatTab("tab4", "tab2");
  assert.deepEqual(bound(), {});
});

test("side chats follow a new chat to its saved id and go when it is deleted", () => {
  save("n1", "new:x");
  adoptSideChats("new:x", "single:x");
  assert.deepEqual([closed("new:x"), closed("single:x")], [[], ["n1"]]);
  forgetSideChats("single:x");
  assert.deepEqual(closed("single:x"), []);
});

test("a temporary chat's side chats never reach storage, even saved before it turned temporary", () => {
  save("kept", "single:kept");
  save("n1", "new:x");
  save("n1", "new:x", true);
  bindSideChatTab("tab1", "kept");
  assert.deepEqual(closed("new:x"), ["n1"]);
  assert.deepEqual(stored().sessions.map((session) => session.id), ["kept"]);
  // Reopened once its chat is no longer temporary, it saves unmarked.
  bindSideChatTab("tab2", "n1");
  assert.equal(tabSideChatTemporary("tab2"), true);
  save("n1", "new:x");
  assert.deepEqual(stored().sessions.map((session) => session.id), ["kept"]);
  // A new window restores no tabs to release a binding.
  assert.equal("open" in stored(), false);
  const side = readSrc("features/chat/components/side-chat.tsx");
  assert.doesNotMatch(side, /temporary = (false|state\.incognito)/);
  assert.match(side, /const title = temporary \|\| tabSideChatTemporary\(tabId\) \? "" : threadTitle\(/);
  assert.match(side, /bindSideChatTab\(tabId, session\.id\);\s*aui\.thread\(\)\.import\(session\.repo/);
});

test("a side chat is named after its first question and says how long ago it was", async () => {
  const say = (role: string, text: string) => ({ role, content: [{ type: "text", text }] });
  assert.equal(sideChatTitle([say("assistant", "hi"), say("user", "  hello\nmore")]), "hello");
  assert.equal(sideChatTitle([say("user", "x".repeat(60))]).length, 40);
  registerBundlerResolver();
  const { timeAgo } = await import("../src/features/chat/lib/time-ago.ts");
  const now = 1_000 * 86_400_000;
  for (const [seconds, text] of [[5, ""], [300, "5 min. ago"], [3 * 3600, "3 hr. ago"], [49 * 3600, "2 days ago"]] as const)
    assert.equal(timeAgo("en", now - seconds * 1000, now), text);
});

test("another window's saves and deletions arrive, and this window's unsaved side chats stay", () => {
  save("mine", "single:a");
  save("temp", "single:t", true);
  const theirs = { ...useSideChatHistory.getState().sessions[1], id: "theirs", updatedAt: 5 };
  // Theirs was saved, "mine" deleted there.
  const merged = mergeSideChats([theirs], useSideChatHistory.getState().sessions);
  assert.deepEqual(merged.map((session) => session.id), ["theirs", "temp"]);
});

test("saved side chats fit a total budget, newest first", () => {
  const big = { messages: ["x".repeat(900_000)] };
  for (const id of ["old", "middle", "new"]) saveSideChat({ id, chat: "single:a", title: id, updatedAt: 1, repo: big });
  assert.deepEqual(stored().sessions.map((session) => session.id), ["new", "middle"]);
  assert.deepEqual(closed("single:a"), ["new", "middle", "old"]);
});
