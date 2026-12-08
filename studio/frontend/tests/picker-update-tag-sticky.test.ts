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
  assert.match(src, /knownUpdates\.current\.set\(key, updated\)/);
  assert.match(src, /const known = knownUpdates\.current\?\.get\(key\)/);
  // Kept for a day in storage, and a Hub read the picker already makes is the only thing that replaces it.
  assert.match(src, /KNOWN_UPDATES_TTL_MS = 24 \* 60 \* 60 \* 1000/);
  assert.match(src, /forgetKnownUpdate\(knownUpdates\.current, repoId, variant\.quant\)/);
  assert.doesNotMatch(src, /knownUpdates\.current\.clear\(\)/);
});
