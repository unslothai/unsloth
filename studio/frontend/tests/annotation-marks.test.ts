// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, test } from "node:test";

// Unsent annotations stay with their tab and document, whatever happens to the view that drew them.
register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { chatKeyOfThread, useBrowserStore } = await import("../src/features/browser/store.ts");
const {
  addMark,
  commentOn,
  documentOf,
  markCount,
  marksKey,
  marksOf,
  parseMarks,
  removeMarks,
  serializeMarks,
  useAnnotateMarks,
} = await import("../src/features/browser/annotate-marks.ts");

const store = () => useBrowserStore.getState();
const active = () => {
  const { tabs, activeTabId } = store();
  const tab = tabs.find((candidate) => candidate.id === activeTabId);
  assert.ok(tab);
  return tab;
};
const lines = (first: number) => ({ kind: "lines" as const, view: "source", first, last: first, text: "x" });
const mark = (request: string, first = 1) => ({ quote: "x", request, anchor: lines(first) });
const requests = (key = marksKey(active())) => marksOf(key).map((entry) => entry.request);
const openFile = (key: string) => store().openFile({ blob: new Blob(["x"]), name: `${key}.txt`, key });

let chat = 0;
beforeEach(() => {
  useAnnotateMarks.setState({ documents: {} });
  store().showChat(chatKeyOfThread(`marks-${++chat}`));
  store().openPanel();
});

test("marks survive another tab, a closed panel and a floating window, and bring their mode back", () => {
  openFile("b");
  const other = active();
  openFile("a");
  const file = active();
  store().setAnnotating(file.id);
  addMark(file, mark("one"));
  store().activateTab(other.id);
  assert.equal(store().annotateTabId, null);
  store().activateTab(file.id);
  assert.equal(store().annotateTabId, file.id);
  store().closePanel();
  assert.equal(store().annotateTabId, null);
  store().openPanel();
  assert.equal(store().annotateTabId, file.id);
  store().setFloating(true);
  assert.equal(store().annotateTabId, null);
  store().setFloating(false);
  assert.equal(store().annotateTabId, file.id);
  assert.deepEqual(requests(), ["one"]);
});

test("a tab left by choice, or with nothing marked, does not start annotating again", () => {
  openFile("b");
  const other = active();
  openFile("a");
  const file = active();
  store().setAnnotating(file.id);
  store().activateTab(other.id);
  store().activateTab(file.id);
  assert.equal(store().annotateTabId, null);
  store().setAnnotating(file.id);
  addMark(file, mark("one"));
  store().setAnnotating(null);
  store().activateTab(other.id);
  store().activateTab(file.id);
  assert.equal(store().annotateTabId, null);
  assert.equal(markCount(active()), 1);
});

test("removed marks come back where they were, beside any made since", () => {
  openFile("a");
  const key = marksKey(active());
  assert.ok(key);
  const ids = ["one", "two", "three"].map((request) => addMark(active(), mark(request)));
  const undo = removeMarks(key, [ids[1] as number]);
  commentOn(key, ids[0] as number, "uno");
  addMark(active(), mark("four"));
  assert.deepEqual(requests(), ["uno", "three", "four"]);
  undo();
  assert.deepEqual(requests(), ["uno", "two", "three", "four"]);
  const undoAll = removeMarks(key, marksOf(key).map(({ id }) => id));
  assert.equal(marksOf(key).length, 0);
  undoAll();
  undoAll();
  assert.deepEqual(requests(), ["uno", "two", "three", "four"]);
});

test("a document opened again after its tab closed takes its marks up, in the same chat only", () => {
  openFile("a");
  addMark(active(), mark("one"));
  store().closeTab(active().id);
  const own = store().chat;
  store().showChat(chatKeyOfThread("elsewhere"));
  openFile("a");
  assert.deepEqual(requests(), []);
  store().showChat(own);
  openFile("a");
  assert.deepEqual(requests(), ["one"]);
});

test("a new chat's marks follow it to its saved id, and go with it when it is deleted", () => {
  openFile("a");
  addMark(active(), mark("one"));
  const saved = chatKeyOfThread(`saved-${chat}`);
  store().adoptChat(store().chat, saved);
  assert.deepEqual(requests(), ["one"]);
  assert.equal(Object.values(useAnnotateMarks.getState().documents)[0]?.chat, saved);
  store().forgetChat(saved);
  assert.deepEqual(useAnnotateMarks.getState().documents, {});
});

test("each web page has its own marks; a page that rewrites its own address keeps them", () => {
  store().openUrl("https://shop.example/items?page=1#top");
  store().updateTab(active().id, { loading: false });
  assert.equal(documentOf(active()), "web:https://shop.example/items?page=1");
  addMark(active(), mark("one"));
  store().updateTab(active().id, { displayUrl: "https://shop.example/items?page=1&sort=price" });
  assert.deepEqual(requests(), ["one"]);
  store().updateTab(active().id, { displayUrl: "https://shop.example/cart" });
  assert.deepEqual(requests(), []);
  store().updateTab(active().id, { displayUrl: "https://shop.example/items?page=1&sort=price" });
  assert.deepEqual(requests(), ["one"]);
  store().navigate(active().id, { url: "https://shop.example/items?page=2" });
  assert.deepEqual(requests(), []);
  store().goBack(active().id);
  assert.deepEqual(requests(), ["one"]);
  assert.match(documentOf({ ...active(), displayUrl: "https://app.example/#/cart" }) ?? "", /#\/cart$/);
});

test("marks are stored for a reload of the window, except a temporary chat's", () => {
  openFile("a");
  addMark(active(), mark("kept"));
  openFile("b");
  addMark(active(), mark("temporary"), true);
  const raw = serializeMarks(useAnnotateMarks.getState().documents);
  assert.ok(raw && !raw.includes('"temporary"'));
  const read = Object.values(parseMarks(raw));
  assert.deepEqual(read.map(({ marks }) => marks.map(({ request }) => request)), [["kept"]]);
  assert.deepEqual(read[0]?.marks[0]?.anchor, lines(1));
});

test("stored marks that don't read as marks are dropped", () => {
  assert.deepEqual(parseMarks("junk"), {});
  assert.deepEqual(parseMarks('{"version":2,"documents":{}}'), {});
  const documents = {
    a: { tabId: "t", chat: "c", document: "file:a", marks: [{ id: 1, quote: "q", request: "r", anchor: { kind: "other" } }, null] },
    b: { tabId: "t", chat: "c", document: "file:b", marks: [{ id: 2, quote: "q", request: "r", anchor: lines(3) }, { id: "x" }] },
    c: { tabId: 4 },
  };
  assert.deepEqual(Object.keys(parseMarks(JSON.stringify({ version: 1, documents }))), ["b"]);
});
