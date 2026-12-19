// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { readFileSync } from "node:fs";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { chatTabs, currentEntry, useBrowserStore } = await import("../src/features/browser/store.ts");
const { parseTabSession, serializeTabSession } = await import("../src/features/browser/tab-session.ts");

const shown = () =>
  chatTabs(useBrowserStore.getState()).map((tab) => {
    const entry = currentEntry(tab);
    if (entry.kind !== "surface") return entry.kind;
    return entry.surface === "research" ? `research:${entry.runId}` : entry.surface;
  });

test("a Studio view opens once per chat: opening it again shows its tab, and research gets one tab per run", () => {
  const store = useBrowserStore.getState();
  for (const tab of chatTabs(store)) store.closeTab(tab.id);
  store.openSurface({ surface: "files" });
  const files = useBrowserStore.getState().activeTabId;
  store.openUrl("https://a.example/", { newTab: true });
  store.openSurface({ surface: "files" });
  assert.equal(useBrowserStore.getState().activeTabId, files);
  assert.equal(useBrowserStore.getState().open, true);
  store.openSurface({ surface: "research", runId: "r1" });
  store.openSurface({ surface: "research", runId: "r2" });
  store.openSurface({ surface: "research", runId: "r1" });
  assert.deepEqual(shown(), ["files", "web", "research:r1", "research:r2"]);
  assert.equal(chatTabs(useBrowserStore.getState()).find((tab) => tab.id === useBrowserStore.getState().activeTabId)?.openKey, "surface:research:r1");
});

test("picking a view on a new tab turns that tab into it, or closes it when the view is already open", () => {
  const store = useBrowserStore.getState();
  for (const tab of chatTabs(store)) store.closeTab(tab.id);
  store.newTab();
  const blank = useBrowserStore.getState().activeTabId ?? "";
  store.openSurface({ surface: "files" }, blank);
  assert.deepEqual(shown(), ["files"]);
  assert.equal(useBrowserStore.getState().activeTabId, blank);
  store.newTab();
  const second = useBrowserStore.getState().activeTabId ?? "";
  store.openSurface({ surface: "files" }, second);
  assert.deepEqual(shown(), ["files"]);
  assert.equal(useBrowserStore.getState().activeTabId, blank);
  // A tab that moved on from its new tab page is not taken over.
  store.openUrl("https://b.example/", { newTab: true });
  const web = useBrowserStore.getState().activeTabId ?? "";
  store.openSurface({ surface: "research", runId: "r9" }, web);
  assert.deepEqual(shown(), ["files", "web", "research:r9"]);
});

test("a reload keeps Studio view tabs, a research tab with its run id; unknown views are dropped", () => {
  const base = { title: "", favicon: null, documentType: null, displayUrl: null, loading: false, reloadKey: 0, zoom: 1, nativeHistory: null, nativeError: null, customTitle: null, muted: false, pinnedId: null, chat: "single:a" };
  const tab = (id: string, entry: Record<string, unknown>, openKey: string) => ({ ...base, id, history: [entry], index: 0, openKey });
  const tabs = [
    tab("files", { kind: "surface", surface: "files" }, "surface:files"),
    tab("plan", { kind: "surface", surface: "plan" }, "surface:plan"),
    tab("side", { kind: "surface", surface: "side" }, "surface:side"),
    tab("research", { kind: "surface", surface: "research", runId: "r1" }, "surface:research:r1"),
    tab("bogus", { kind: "surface", surface: "terminal" }, "surface:terminal"),
    tab("no-run", { kind: "surface", surface: "research" }, "surface:research:undefined"),
  ];
  // biome-ignore lint/suspicious/noExplicitAny: saved data is untrusted by design
  const raw = serializeTabSession({ tabs: tabs as any, chat: "single:a", chats: {}, open: true, activeTabId: "files", fullView: false, floating: false });
  const restored = parseTabSession(raw);
  assert.deepEqual(
    restored.tabs.map((restoredTab) => [restoredTab.id, restoredTab.openKey]),
    [["files", "surface:files"], ["plan", "surface:plan"], ["side", "surface:side"], ["research", "surface:research:r1"]],
  );
});

test("Studio views hide the address bar and bookmarks, which are for pages", () => {
  const panel = readFileSync(new URL("../src/features/browser/browser-panel.tsx", import.meta.url), "utf8");
  assert.match(panel, /\(floating \|\| surfaceShown\) && "!hidden"/);
  assert.match(panel, /floatingFileControls \|\| floating \|\| surfaceShown \? null : \(\s*<BookmarksBar/);
});
