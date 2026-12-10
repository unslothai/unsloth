// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  createSettingsSearchIndex,
  settingsSearchRows,
} from "../src/features/settings/settings-search.ts";
import { readSrcAsync } from "./helpers/kit.ts";

const manager = await readSrcAsync(
  "features/settings/components/memory-manager-section.tsx",
);
const personalization = await readSrcAsync(
  "features/settings/tabs/personalization-tab.tsx",
);
const api = await readSrcAsync("features/settings/api/memory-manager.ts");
const search = createSettingsSearchIndex({
  desktop: false,
  closeToTray: false,
  menuBarIcon: false,
});

test("Personalization mounts the memory manager and search finds it", () => {
  assert.match(personalization, /<MemoryManagerSection \/>/);
  const rows = settingsSearchRows(
    search.personalization,
    "personalization",
    (key) => key,
  );
  const labels = rows.map((row) => row.label);
  assert.ok(labels.includes("Memory manager"));
  assert.ok(labels.includes("Semantic retrieval"));
});

test("the manager keeps temporary chats out of persistent memory", () => {
  assert.match(manager, /!incognito/);
  assert.match(manager, /activeThreadId/);
});

test("destructive controls confirm before deleting", () => {
  assert.match(manager, /setConfirmDelete/);
  assert.match(manager, /setConfirmClear/);
  assert.match(manager, /AlertDialog/);
});

test("the API client uses the backend memory routes", () => {
  assert.match(api, /\/api\/settings\/memory\/records/);
  assert.match(api, /\/api\/settings\/memory\/maintenance\/run/);
  assert.match(api, /\/api\/settings\/memory\/clear/);
  assert.match(api, /\/api\/settings\/memory\/conflicts/);
});
