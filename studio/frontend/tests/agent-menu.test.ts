// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

test("deleting the agent always asks first", async () => {
  const menu = await readSrcAsync("features/claw/chat/claw-agent-menu.tsx");
  assert.match(menu, /delete: \{[^}]*run: \(\) => setConfirming\(true\)/);
  assert.equal(menu.match(/erase\(\)/g)?.length, 1);
  assert.match(menu, /onConfirm=\{\(\) => \{\s*setConfirming\(false\);\s*void erase\(\)/);
});
