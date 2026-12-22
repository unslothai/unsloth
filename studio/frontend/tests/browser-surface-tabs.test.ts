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
  const tabs = [["plan"], ["research", "r1"], ["terminal"], ["research"]].map(([surface, runId], index) => ({ ...tab, id: `${index}`, openKey: ["surface", surface, runId].filter(Boolean).join(":"), history: [{ kind: "surface", surface, runId }] }));
  // biome-ignore lint/suspicious/noExplicitAny: saved data is untrusted by design
  const raw = serializeTabSession({ ...state(), tabs: tabs as any, activeTabId: "0" });
  assert.deepEqual(parseTabSession(raw).tabs.map(({ openKey }) => openKey), ["surface:plan", "surface:research:r1"]);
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
  assert.deepEqual(arrangeTiles(["plan", "side"], null), ["plan", "side"]);
  assert.deepEqual(arrangeTiles(["plan", "side", "files"], ["side", "activity"]), ["side", "plan", "files"]);
});
