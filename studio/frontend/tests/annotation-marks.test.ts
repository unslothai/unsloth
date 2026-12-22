// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { chatKeyOfThread, useBrowserStore } = await import("../src/features/browser/store.ts");
const { addMark, documentOf, marksKey, marksOf, parseMarks, removeMarks, serializeMarks, useAnnotateMarks } = await import(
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
  assert.equal(leaveAndReturn(), null);
  store().setAnnotating(file.id);
  mark("one");
  assert.equal(leaveAndReturn(), file.id);
  for (const [hide, show] of [[() => store().closePanel(), () => store().openPanel()], [() => store().setFloating(true), () => store().setFloating(false)]]) {
    hide!();
    assert.equal(store().annotateTabId, null);
    show!();
    assert.equal(store().annotateTabId, file.id);
  }
  store().setAnnotating(null);
  assert.equal(leaveAndReturn(), null);
  assert.deepEqual(requests(), ["one"]);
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

test("marks follow their file and chat, and go when the chat is deleted", () => {
  open("a");
  mark("one");
  store().closeTab(active().id);
  const own = store().chat;
  store().showChat(chatKeyOfThread("elsewhere"));
  open("a");
  assert.deepEqual(requests(), []);
  store().showChat(own);
  open("a");
  const saved = chatKeyOfThread(`saved-${chat}`);
  store().adoptChat(own, saved);
  assert.deepEqual(requests(), ["one"]);
  store().forgetChat(saved);
  assert.deepEqual(useAnnotateMarks.getState().documents, {});
});

test("each web page has its own marks, kept when it rewrites its own address", () => {
  const show = (displayUrl: string) => (store().updateTab(active().id, { displayUrl }), requests());
  store().openUrl("https://shop.example/items?page=1#top");
  store().updateTab(active().id, { loading: false });
  assert.equal(documentOf(active()), "web:https://shop.example/items?page=1");
  mark("one");
  assert.deepEqual(show("https://shop.example/items?page=1&sort=price"), ["one"]);
  assert.deepEqual(show("https://shop.example/cart"), []);
  assert.match(documentOf({ ...active(), displayUrl: "https://app.example/#/cart" }) ?? "", /#\/cart$/);
});

test("stored marks survive a reload, without temporary chats or malformed entries", () => {
  open("a");
  mark("kept");
  open("b");
  mark("temporary", true);
  const raw = serializeMarks(useAnnotateMarks.getState().documents)!;
  const { version, documents } = JSON.parse(raw);
  const [key, good] = Object.entries<{ marks: unknown[] }>(documents)[0]!;
  const read = parseMarks(JSON.stringify({ version, documents: { [key]: { ...good, marks: [...good.marks, null, { id: "x" }] }, bad: { tabId: 4 } } }));
  assert.deepEqual(Object.values(read).map(({ marks }) => marks.map(({ request }) => request)), [["kept"]]);
  for (const text of ["junk", '{"version":2,"documents":{}}']) assert.deepEqual(parseMarks(text), {});
});
