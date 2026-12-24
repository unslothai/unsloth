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

test("an Unsloth view opens once per chat, research once per run, and a new tab turns into it or closes", () => {
  state().newTab();
  const files = active();
  state().openSurface({ surface: "files" }, files);
  assert.deepEqual([shown(), active()], [["files"], files]);
  state().newTab();
  state().openSurface({ surface: "files" }, active());
  assert.deepEqual([shown(), active(), state().open], [["files"], files, true]);
  for (const runId of ["r1", "r2", "r1"]) state().openSurface({ surface: "research", runId });
  assert.deepEqual(shown(), ["files", "research:r1", "research:r2"]);
  assert.equal(chatTabs(state()).find((tab) => tab.id === active())?.openKey, "surface:research:r1");
});

test("a reload keeps Unsloth view tabs, a research tab with its run id; unknown views are dropped", () => {
  state().openSurface({ surface: "side" });
  const [tab] = chatTabs(state());
  const tabs = [["plan"], ["monitor"], ["research", "r1"], ["terminal"], ["research"]].map(([surface, runId], index) => ({ ...tab, id: `${index}`, openKey: ["surface", surface, runId].filter(Boolean).join(":"), history: [{ kind: "surface", surface, runId }] }));
  // biome-ignore lint/suspicious/noExplicitAny: saved data is untrusted by design
  const raw = serializeTabSession({ ...state(), tabs: tabs as any, activeTabId: "0" });
  assert.deepEqual(parseTabSession(raw).tabs.map(({ openKey }) => openKey), ["surface:plan", "surface:monitor", "surface:research:r1"]);
});

test("the panel button's menu has one way to the browser, and offers research and closed tabs", () => {
  const toggle = readSrc("features/browser/browser-toggle.tsx");
  const menu = toggle.slice(toggle.indexOf("<DropdownMenuContent"));
  assert.match(menu, /onSelect=\{showBrowser\}/);
  assert.doesNotMatch(menu, /openTab\(/, "New tab does what Browser does");
  assert.match(menu, /canReopen \? \(\s*<DropdownMenuItem onSelect=\{reopenClosedTab\}>/);
  assert.match(readSrc("features/browser/surface-tab.tsx"), /MENU_ORDER[^=]*= \[\.\.\.SURFACE_ORDER, "research"\]/);
});

test("Browser opens its start page in place of a blank tab, then returns to it or to the page it became", () => {
  const entries = () => chatTabs(state()).map(currentEntry);
  state().newTab();
  state().openBrowser();
  assert.deepEqual(entries(), [{ kind: "newtab", web: true }]);
  const start = active();
  state().newTab();
  state().openBrowser();
  assert.equal(active(), start);
  assert.equal(chatTabs(state()).length, 2);
  state().navigate(start, { url: "https://one.example/" });
  state().newTab();
  state().openBrowser();
  assert.equal(active(), start);
  assert.equal(entries()[0].kind, "web");
});

test("the browser's start page outlives a reload and a switch to another chat", () => {
  state().openBrowser();
  const { chat } = state();
  const kept = parseTabSession(serializeTabSession(state()));
  assert.deepEqual(kept.tabs.at(-1)?.history, [{ kind: "newtab", web: true }]);
  state().showChat("another-chat");
  state().showChat(chat);
  assert.deepEqual(chatTabs(state()).map(currentEntry), [{ kind: "newtab", web: true }]);
});
