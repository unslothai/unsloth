// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as history from "../src/features/chat/stores/side-chat-history.ts";

const { bindSideChatTab: bind, releaseSideChatTab: release, restoreSideChatTab: restore, useSideChatHistory: store } = history;
const save = (id: string, chat: string, extra = {}) => history.saveSideChat({ id, chat, title: id, updatedAt: 1, repo: { messages: [] }, ...extra });
const ids = (sessions: { id: string }[]) => sessions.map(({ id }) => id);
const closed = (chat: string) => ids(history.closedSideChats(store.getState(), chat));
const stored = () => history.storedSideChats(store.getState());

test.beforeEach(() => store.setState({ sessions: [], open: {} }));

test("side chats are offered only in their own chat, newest first, up to ten, and not while a tab shows them", () => {
  for (let index = 0; index < 12; index++) save(`s${index}`, "single:a");
  bind("tab1", "s11");
  assert.deepEqual(closed("single:a"), Array.from({ length: 9 }, (_, index) => `s${10 - index}`));
});

test("a reopened tab takes back its side chat, unless another tab shows it", () => {
  save("s1", "single:a");
  bind("tab1", "s1");
  release("tab1");
  for (const tab of ["tab2", "tab3"]) restore(tab, "tab1");
  assert.deepEqual(store.getState().open, { tab2: "s1" });
});

test("side chats follow a new chat to its saved id and go when it is deleted", () => {
  save("n1", "new:x");
  history.adoptSideChats("new:x", "single:x");
  assert.deepEqual([closed("new:x"), closed("single:x")], [[], ["n1"]]);
  history.forgetSideChats("single:x");
  assert.deepEqual(closed("single:x"), []);
});

test("a temporary chat's side chats never reach storage, even when one save is temporary and others are not", () => {
  save("kept", "single:kept");
  for (const extra of [{}, { temporary: true }, {}]) save("n1", "new:x", extra);
  bind("tab", "n1");
  assert.equal(history.tabSideChatTemporary("tab"), true);
  assert.deepEqual([ids(stored().sessions), Object.keys(stored())], [["kept"], ["sessions"]]);
});

test("another window's saves and deletions arrive, and this window's unsaved side chats stay", () => {
  save("mine", "single:a");
  save("temp", "single:t", { temporary: true });
  const { sessions } = store.getState();
  assert.deepEqual(ids(history.mergeSideChats([{ ...sessions[1], id: "theirs", updatedAt: 5 }], sessions)), ["theirs", "temp"]);
});

test("a deleted side chat is gone from storage, and Undo puts it back in its place", () => {
  for (const [id, updatedAt] of [["old", 1], ["mid", 2], ["new", 3]] as const) save(id, "single:a", { updatedAt });
  const undo = history.deleteSideChat("mid");
  assert.deepEqual(ids(stored().sessions), ["new", "old"]);
  undo();
  undo();
  assert.deepEqual(closed("single:a"), ["new", "mid", "old"]);
});
