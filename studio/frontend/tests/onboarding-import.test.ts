// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { importableApps } from "../src/features/onboarding/lib/importable.ts";
import { readSrc } from "./helpers/kit.ts";

const SOURCES = ["claude", "ollama", "strata", "jan"] as const;

test("the first page offers apps that hold chats and were never imported", () => {
  assert.deepEqual(
    importableApps(
      SOURCES,
      {
        claude: { chats: 12 },
        ollama: { chats: 0 },
        strata: { chats: 1 },
        jan: null,
      },
      { claude: { lastImportedAt: null }, strata: { lastImportedAt: 5 } },
    ),
    [{ source: "claude", chats: 12 }],
  );
});

test("the first page offers nothing when nothing was found", () => {
  assert.deepEqual(importableApps(SOURCES, {}, {}), []);
});

test("the dialog holds the import, so leaving the first page or its hidden copy never starts another", () => {
  const dialog = readSrc(
    "features/onboarding/components/onboarding-dialog.tsx",
  );
  assert.equal(dialog.match(/useChatImport\(/g)?.length, 1);
  assert.doesNotMatch(
    readSrc("features/onboarding/components/onboarding-steps.tsx"),
    /useChatImport\(/,
  );
});
