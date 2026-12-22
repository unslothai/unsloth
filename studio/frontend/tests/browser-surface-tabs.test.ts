// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { chatTabs, currentEntry, useBrowserStore } = await import("../src/features/browser/store.ts");
const { arrangeTiles } = await import("../src/features/browser/open-tiles-store.ts");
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

test("the step list has one name wherever it shows, in every language", async () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  for (const file of readdirSync(dir)) {
    const [locale] = Object.values(await import(new URL(file, dir).href)) as (typeof import("../src/i18n/locales/en.ts").en)[];
    assert.ok(locale.browser.surfaces.plan, file);
    assert.equal(locale.chatFiles.summary.plan, locale.browser.surfaces.plan, file);
  }
});

test("tiles keep the default order until one is moved; new ones join at the end, missing ones leave no gap", () => {
  assert.deepEqual(arrangeTiles(["runSettings", "plan", "side"], null), ["runSettings", "plan", "side"]);
  assert.deepEqual(arrangeTiles(["runSettings", "plan", "side", "files"], ["side", "runSettings"]), ["side", "runSettings", "plan", "files"]);
  assert.deepEqual(arrangeTiles(["plan"], ["side", "plan"]), ["plan"]);
});
