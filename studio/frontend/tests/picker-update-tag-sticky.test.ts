// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The "Update" tag the Hub read finds must survive the disk read that redoes the quant list each time the picker opens.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const src = readFileSync(
  new URL(
    "../src/components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
    import.meta.url,
  ),
  "utf8",
);

test("Hub-found updates are remembered per row and reapplied to the disk read", () => {
  assert.match(src, /knownUpdates\.current \?\?= readKnownUpdates\(\)/);
  assert.match(src, /map\.set\(key, updated\);\s*knownUpdatesAt\.set\(key, Date\.now\(\)\)/);
  assert.match(src, /const known = knownUpdates\.current\?\.get\(key\)/);
  // Kept for a day in storage, and a Hub read the picker already makes is the only thing that replaces it.
  assert.match(src, /KNOWN_UPDATES_TTL_MS = 24 \* 60 \* 60 \* 1000/);
  assert.match(src, /forgetKnownUpdate\(knownUpdates\.current, repoId, variant\.quant\)/);
  assert.doesNotMatch(src, /knownUpdates\.current\.clear\(\)/);
});

test("a background scan fills the cache one repo at a time, when idle, without re-asking fresh rows", () => {
  assert.match(src, /KNOWN_UPDATES_RECHECK_MS = 6 \* 60 \* 60 \* 1000/);
  assert.match(src, /!knownUpdatesFresh\(row\.key\) &&\s*!scanFailed\.current\.has\(row\.key\)/);
  assert.match(src, /await idle\(\);/);
  assert.match(src, /if \(document\.hidden\)/);
  assert.match(src, /for \(const row of due\)/);
  // The expanded-row read leaves a row alone while its answer is fresh.
  assert.match(src, /!knownUpdatesFresh\(row\.key\) &&\s*updatesReadAt\.current\.get\(row\.key\) !== quantsEpoch/);
});

test("the Update tag is pressable and asks the same question the menu does", () => {
  assert.match(src, /const UPDATE_PRESS_HINT = "A newer upload is on Hugging Face\. Click to update\."/);
  // A span, not a button: the tag sits inside the row's own button.
  assert.match(src, /role: "button" as const/);
  assert.match(src, /onUpdate: pressUpdateFor\(row, variant\)/);
  assert.match(src, /<UpdateConfirmDialog[\s\S]*?tagUpdateInfo\.onConfirm/);
  assert.match(src, /updatable\.length === 1/);
});
