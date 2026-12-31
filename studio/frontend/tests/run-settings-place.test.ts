// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { runSettingsPlace } from "../src/features/chat/stores/run-settings-dock.ts";
import { readSrc } from "./helpers/kit.ts";

test("closed Run settings stays where it is when the side panel opens or closes", () => {
  assert.equal(runSettingsPlace(false, null, "slot"), null, "the side panel opens");
  assert.equal(runSettingsPlace(false, null, null), null, "and closes again");
});

test("Run settings moves over the side panel when it opens, and stays there once closed", () => {
  assert.equal(runSettingsPlace(true, null, "slot"), "slot");
  assert.equal(runSettingsPlace(false, "slot", "slot"), "slot");
  assert.equal(runSettingsPlace(true, "slot", "slot"), "slot");
});

test("Run settings goes back to its own column with the side panel, open or closed", () => {
  assert.equal(runSettingsPlace(true, "slot", null), null);
  assert.equal(runSettingsPlace(false, "slot", null), null, "never left in a slot that is gone");
  assert.equal(runSettingsPlace(false, "slot", "another"), null);
});

test("the settings panel takes its place from this rule", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(sheet, /const dockSlot = runSettingsPlace\(open, placed, slot\);/);
  assert.match(sheet, /return dockSlot \? createPortal\(aside, dockSlot\) : aside;/);
});
