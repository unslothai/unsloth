// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { defaultInferenceParams, getDeletablePreset } = await import(
  "../src/features/chat/presets/preset-policy.ts"
);

test("Delete only targets the selected custom preset while its name is visible", () => {
  const writer = { name: "Writer", params: defaultInferenceParams };
  const editor = { name: "Editor", params: defaultInferenceParams };
  const saved = [writer, editor];
  for (const typed of ["Writer", "", "  ", "editor", "New preset", "Default"]) {
    assert.equal(getDeletablePreset(saved, "Editor", typed), null);
  }
  assert.equal(getDeletablePreset(saved, "Editor", " Editor "), editor);
  assert.equal(getDeletablePreset(saved, "Writer", "Writer"), writer);
  assert.equal(getDeletablePreset(saved, "Default", "Default"), null);
  assert.equal(
    getDeletablePreset([{ name: "Default", params: defaultInferenceParams }, writer], "Default", "Default"),
    null,
  );
  assert.equal(getDeletablePreset([writer], "Editor", "Editor"), null);
});

test("Run settings gates Delete on getDeletablePreset and restores the input on preset pick", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(
    sheet,
    /const deletablePreset = settingsHydrated\s*\?\s*getDeletablePreset\(customPresets, activePreset, presetNameInput\)\s*:\s*null;/,
  );
  const apply = sheet.match(/function applyPreset\(name: string\) \{[\s\S]*?\n {2}\}\n/)?.[0];
  assert.ok(apply, "applyPreset");
  assert.match(apply, /setActivePreset\(name\);\s*\n\s*setPresetNameInput\(name\);/);
  const remove = sheet.match(/function deletePreset\(\) \{[\s\S]*?\n {2}\}\n/)?.[0];
  assert.ok(remove, "deletePreset");
  assert.match(remove, /if \(!deletablePreset\) return;/);
  assert.match(remove, /setPresetNameInput\(fallbackPreset\.name\);/);
  assert.match(sheet, /onClick=\{deletePreset\}\s*\n\s*disabled=\{!deletablePreset\}/);
});
