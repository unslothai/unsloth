// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { useSettingsDialogStore } from "../src/features/settings/stores/settings-dialog-store.ts";
import { readSrc } from "./helpers/kit.ts";

test("Settings opens on the tab list unless something asked for a tab", () => {
  const { openDialog, browseTabs, openLogs, closeDialog } =
    useSettingsDialogStore.getState();
  const browsing = () => useSettingsDialogStore.getState().browsing;
  openDialog();
  assert.equal(browsing(), true);
  openLogs();
  assert.equal(browsing(), false);
  browseTabs();
  assert.equal(browsing(), true);
  closeDialog();
  openDialog("about");
  assert.equal(browsing(), false);
  closeDialog();
});

test("the phone bar can find each page's title", () => {
  for (const page of [
    "chat/projects-page",
    "library/library-page",
    "hub/components/page-heading",
    "data-recipes/pages/data-recipes-page",
    "export/export-page",
    "studio/studio-page",
    "monitor/monitor-page",
    "benchmarks/benchmarks-page",
    "translate/translate-page",
    "scheduled-tasks/tasks-page",
    "characters/components/characters-page-header",
  ])
    assert.match(readSrc(`features/${page}.tsx`), /"page-title[ "]/, page);
});
