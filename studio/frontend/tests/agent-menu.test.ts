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

test("the agent's Run settings leave out what does not reach it", async () => {
  const sheet = await readSrcAsync("features/chat/chat-settings-sheet.tsx");
  for (const key of ["Preset", "System Prompt"]) {
    const at = sheet.indexOf(`stateKey="${key}"`);
    assert.match(sheet.slice(at - 160, at), /\{inAgent \? null : \(/, key);
  }
  assert.match(sheet, /\{inAgent \? null : \(\s*<>\s*\{showStudioToolLoopControls \? \(/);
});

test("the model is chosen in the message box alone; Run settings is in the menu", async () => {
  const [pane, picker, menu] = await Promise.all(
    ["settings/claw-settings-pane.tsx", "pickers.tsx", "chat/claw-agent-menu.tsx"].map((file) =>
      readSrcAsync(`features/claw/${file}`),
    ),
  );
  assert.doesNotMatch(pane, /ClawModelPicker|ClawModelRow|settings\.model/);
  assert.doesNotMatch(picker, /runSettings/i);
  assert.match(menu, /run: showAgentRunSettings/);
});
