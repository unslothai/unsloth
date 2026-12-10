// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const readSrc = (path: string) =>
  readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

test("the sidebar links to the picker's Run settings instead of embedding them", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.doesNotMatch(page, /<ModelConfigPage/);
  assert.doesNotMatch(page, /SidebarModelConfig|SidebarFailedLoadConfig/);
  assert.match(page, /<SidebarRunSettingsRow[\s\S]*?onEdit=\{editResidentRunSettings\}/);
  assert.match(page, /<SidebarRunSettingsRow[\s\S]*?failed=\{true\}[\s\S]*?onEdit=\{editFailedRunSettings\}/);
  // Same target and reload path the embedded page used, so saved settings keep their keys.
  assert.match(page, /handOffRunSettings\(residentRunSettingsTarget, handleReloadActiveModel\)/);
  assert.match(page, /handOffRunSettings\(failedRunSettingsTarget, handleLoadFailedModel\)/);
  assert.match(page, /setOwnedConfigRequest\(\{[\s\S]*?target,\s*onRun,\s*\}\)/);
});

test("the picker adopts a handoff's own target and load callback", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /configRequest\.target \?\?\s*modelConfigTarget\(/);
  assert.match(picker, /setConfigRun\(\(\) => configRequest\.onRun \?\? null\)/);
  assert.match(
    picker,
    /if \(configRun\) \{\s*configRun\(config, isDiffusion\);\s*onOpenChange\(false\);\s*return;/,
  );
  // A plain open or a row's gear must not inherit a previous handoff's loader.
  const resets = picker.match(/setConfigRun\(null\)/g) ?? [];
  assert.ok(resets.length >= 2);
});

test("Tools and Retrieval sit above Preset and Sampling in the sidebar", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  const tools = sheet.indexOf('label="Tools"');
  const retrieval = sheet.indexOf('label="Retrieval"');
  const preset = sheet.indexOf('label="Preset"');
  const sampling = sheet.indexOf('label="Sampling"');
  assert.ok(tools > 0 && retrieval > tools);
  assert.ok(preset > retrieval && sampling > preset);
});
