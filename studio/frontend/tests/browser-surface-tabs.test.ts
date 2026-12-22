// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

import { readSrc } from "./helpers/kit.ts";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { chatTabs, currentEntry, useBrowserStore } = await import("../src/features/browser/store.ts");
const { parseTabSession, serializeTabSession } = await import("../src/features/browser/tab-session.ts");

const state = () => useBrowserStore.getState();
const active = () => state().activeTabId ?? "";
const shown = () =>
  chatTabs(state()).map((tab) => {
    const entry = currentEntry(tab);
    if (entry.kind !== "surface") return entry.kind;
    return entry.surface === "research" ? `research:${entry.runId}` : entry.surface;
  });

test.beforeEach(() => {
  for (const tab of chatTabs(state())) state().closeTab(tab.id);
});

test("an Unsloth view opens once per chat, research once per run", () => {
  state().openSurface({ surface: "files" });
  const files = active();
  state().openUrl("https://a.example/", { newTab: true });
  state().openSurface({ surface: "files" });
  assert.deepEqual([active(), state().open], [files, true]);
  for (const runId of ["r1", "r2", "r1"]) state().openSurface({ surface: "research", runId });
  assert.deepEqual(shown(), ["files", "web", "research:r1", "research:r2"]);
  assert.equal(chatTabs(state()).find((tab) => tab.id === active())?.openKey, "surface:research:r1");
});

test("picking a view on a new tab turns that tab into it, or closes it when the view is already open", () => {
  state().newTab();
  const blank = active();
  state().openSurface({ surface: "files" }, blank);
  assert.deepEqual([shown(), active()], [["files"], blank]);
  state().newTab();
  state().openSurface({ surface: "files" }, active());
  assert.deepEqual([shown(), active()], [["files"], blank]);
  // A tab that moved on from its new tab page is not taken over.
  state().openUrl("https://b.example/", { newTab: true });
  state().openSurface({ surface: "research", runId: "r9" }, active());
  assert.deepEqual(shown(), ["files", "web", "research:r9"]);
});

test("a reload keeps Unsloth view tabs, a research tab with its run id; unknown views are dropped", () => {
  const base = { title: "", favicon: null, documentType: null, displayUrl: null, loading: false, reloadKey: 0, zoom: 1, nativeHistory: null, nativeError: null, customTitle: null, muted: false, pinnedId: null, chat: "single:a" };
  const tabs = [["files"], ["plan"], ["side"], ["research", "r1"], ["terminal"], ["research"]].map(([surface, runId], index) => ({
    ...base,
    id: `${index}`,
    history: [{ kind: "surface", surface, runId }],
    index: 0,
    openKey: ["surface", surface, runId].filter(Boolean).join(":"),
  }));
  // biome-ignore lint/suspicious/noExplicitAny: saved data is untrusted by design
  const raw = serializeTabSession({ tabs: tabs as any, chat: "single:a", chats: {}, open: true, activeTabId: "0", fullView: false, floating: false });
  assert.deepEqual(
    parseTabSession(raw).tabs.map((tab) => tab.openKey),
    ["surface:files", "surface:plan", "surface:side", "surface:research:r1"],
  );
});

test("the panel button stays rightmost, and run settings stay reachable with the panel open", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const order = ['aria-label={t("chatPage.runSettingsButton")}', 'aria-label={t("chatPage.openResearchActivity")}', "{panelToggleInSettings ? null : panelToggle}"].map((part) => page.indexOf(part));
  assert.ok(order[0] > 0 && order[0] < order[1] && order[1] < order[2]);
  assert.match(page, /const settingsDockable = browserDocked && !browserFullView && chatActive;/);
  assert.match(readSrc("features/browser/surface-tab.tsx"), /id: "runSettings",[\s\S]*?run: openRunSettings,/);
});

test("the panel's content fades in as its width opens, never after an empty column", () => {
  assert.match(readSrc("features/chat/chat-page.tsx"), /panel\.resize\([\s\S]{0,200}?\);\s*if \(showContextPanel\) setIsArtifactSurfaceVisible\(true\);/);
});

test("only the active blank tab's search takes focus, and views hide the address bar", () => {
  const panel = readSrc("features/browser/browser-panel.tsx");
  assert.match(panel, /if \(hero && tab && useBrowserStore\.getState\(\)\.activeTabId !== tab\.id\) return;/);
  assert.match(panel, /\(floating \|\| surfaceShown\) && "!hidden"/);
});
