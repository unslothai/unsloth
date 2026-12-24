// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { useSettingsDialogStore } from "../src/features/settings/stores/settings-dialog-store.ts";
import { readSrc } from "./helpers/kit.ts";

const settings = () => useSettingsDialogStore.getState();

test("Settings opens on the tab list unless something asked for a tab", () => {
  settings().openDialog();
  assert.equal(settings().browsing, true);
  settings().setActiveTab("voice");
  assert.equal(settings().browsing, false);
  settings().browseTabs();
  assert.equal(settings().browsing, true);
  // A toast's "View logs" can land while the list is up.
  settings().openLogs();
  assert.equal(settings().browsing, false);
  assert.equal(settings().activeTab, "debugging");
  settings().closeDialog();

  settings().openDialog("about");
  assert.equal(settings().browsing, false);
  // The shortcut pressed again keeps the panel that is up.
  settings().openDialog();
  assert.equal(settings().browsing, false);
  settings().closeDialog();
});

test("every page heading the phone bar pins carries the class it looks for", () => {
  assert.match(
    readSrc("components/navbar.tsx"),
    /"\.page-title, \[data-phone-title\]"/,
  );
  for (const page of [
    "features/chat/projects-page.tsx",
    "features/library/library-page.tsx",
    "features/hub/components/page-heading.tsx",
    "features/data-recipes/pages/data-recipes-page.tsx",
    "features/export/export-page.tsx",
    "features/studio/studio-page.tsx",
    "features/monitor/monitor-page.tsx",
    "features/translate/translate-page.tsx",
    "features/scheduled-tasks/tasks-page.tsx",
    "features/characters/components/characters-page-header.tsx",
  ]) {
    assert.match(readSrc(page), /"page-title[ "]/, page);
  }
});

test("the compare pill keeps its width in a collapsed row, as it keeps its label", () => {
  assert.match(
    readSrc("index.css"),
    /\.unsloth-composer-left\[data-pill-compact="true"\] > button\.composer-pill-btn:not\(\[data-keep-label\]\)/,
  );
});

test("the phone bar never covers an open model's Back button, and leaves Chat's thread alone", () => {
  const navbar = readSrc("components/navbar.tsx");
  // The hub's scrolled list stays mounted, hidden, behind the model.
  assert.match(navbar, /getComputedStyle\(el\)\.visibility !== "hidden"/);
  assert.match(navbar, /select: \(s\) => s\.location\.href/);
  assert.match(navbar, /OWN_HEADER = new Set\(\["\/chat"/);
});

test("rows that stand in for a heading name themselves to the phone bar", () => {
  for (const page of [
    "features/library/library-page.tsx",
    "features/characters/pages/character-profile-page.tsx",
    "features/characters/pages/assistant-settings-page.tsx",
  ]) {
    assert.match(readSrc(page), /data-phone-title=\{/, page);
  }
});
