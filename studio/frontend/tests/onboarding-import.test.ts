// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { importOutcome, importableApps } from "../src/features/onboarding/lib/importable.ts";

test("the first page offers only apps that hold chats and were never imported", () => {
  assert.deepEqual(
    importableApps(
      ["claude", "ollama", "strata", "t3code"],
      { claude: { chats: 12 }, ollama: { chats: 0 }, strata: { chats: 1 }, t3code: null },
      { strata: { lastImportedAt: 5 } },
    ),
    [{ source: "claude", chats: 12 }],
  );
});

test("chats the server could not read are not reported as imported", () => {
  const outcome = (newChats: number, warnings: string[]) => importOutcome({ newChats, messages: 0, warnings });
  assert.deepEqual([outcome(2, []), outcome(1, ["a.json"]), outcome(0, ["a.json"])], ["done", "partial", "failed"]);
});
