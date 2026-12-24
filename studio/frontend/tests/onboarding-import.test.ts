// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { importableApps } from "../src/features/onboarding/lib/importable.ts";

test("the first page offers only apps that hold chats and were never imported", () => {
  assert.deepEqual(
    importableApps(
      ["claude", "ollama", "strata", "jan"],
      { claude: { chats: 12 }, ollama: { chats: 0 }, strata: { chats: 1 }, jan: null },
      { strata: { lastImportedAt: 5 } },
    ),
    [{ source: "claude", chats: 12 }],
  );
});
