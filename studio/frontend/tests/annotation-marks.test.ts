// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { chatKeyOfThread, useBrowserStore } = await import("../src/features/browser/store.ts");
const { addMark, marksKey, marksOf, parseMarks, removeMarks, serializeMarks, useAnnotateMarks } = await import(
  "../src/features/browser/annotate-marks.ts"
);

const store = () => useBrowserStore.getState();
const active = () => store().tabs.find(({ id }) => id === store().activeTabId)!;
const anchor = { kind: "lines" as const, view: "source", first: 1, last: 1, text: "x" };
const mark = (request: string, temporary = false) => addMark(active(), { quote: "x", request, anchor }, temporary);
const requests = () => marksOf(marksKey(active())).map(({ request }) => request);
const open = (key: string) => (store().openFile({ blob: new Blob(["x"]), name: `${key}.txt`, key }), active());

let chat = 0;
beforeEach(() => {
  useAnnotateMarks.setState({ documents: {} });
  store().showChat(chatKeyOfThread(`marks-${++chat}`));
  store().openPanel();
});

test("a tab with marks comes back annotating unless it was left by choice", () => {
  const other = open("b");
  const file = open("a");
  const leaveAndReturn = () => (store().activateTab(other.id), store().activateTab(file.id), store().annotateTabId);
  store().setAnnotating(file.id);
  mark("one");
  assert.equal(leaveAndReturn(), file.id);
  store().setAnnotating(null);
  assert.equal(leaveAndReturn(), null);
});

test("undo puts removed marks back in place, once", () => {
  open("a");
  const [, two] = ["one", "two", "three"].map((request) => mark(request));
  const undo = removeMarks(marksKey(active())!, [two!]);
  mark("four");
  assert.deepEqual(requests(), ["one", "three", "four"]);
  undo();
  undo();
  assert.deepEqual(requests(), ["one", "two", "three", "four"]);
});

test("marks stay with their file and chat, and go when the chat is deleted", () => {
  open("a");
  mark("one");
  const own = store().chat;
  store().showChat(chatKeyOfThread("elsewhere"));
  open("a");
  assert.deepEqual(requests(), []);
  store().showChat(own);
  open("a");
  assert.deepEqual(requests(), ["one"]);
  store().forgetChat(own);
  assert.deepEqual(useAnnotateMarks.getState().documents, {});
});

test("each web page has its own marks, kept when it rewrites its own address", () => {
  const show = (displayUrl: string) => (store().updateTab(active().id, { displayUrl }), requests());
  store().openUrl("https://shop.example/items?page=1#top");
  store().updateTab(active().id, { loading: false });
  mark("one");
  assert.deepEqual(show("https://shop.example/items?page=1&sort=price"), ["one"]);
  assert.deepEqual(show("https://shop.example/cart"), []);
});

test("stored marks leave out temporary chats and malformed entries", () => {
  open("a");
  mark("kept");
  open("b");
  mark("temporary", true);
  const raw = serializeMarks(useAnnotateMarks.getState().documents)!;
  assert.deepEqual(Object.values(parseMarks(raw.replace('"marks":[', '"marks":[null,'))).map(({ marks }) => marks.map(({ request }) => request)), [["kept"]]);
  assert.deepEqual(parseMarks("junk"), {});
});
