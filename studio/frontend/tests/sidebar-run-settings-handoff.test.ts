// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const readSrc = (path: string) =>
  readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

const page = readSrc("features/chat/chat-page.tsx");
const picker = readSrc(
  "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
);

test("the sidebar links to the picker's Run settings instead of embedding them", () => {
  assert.doesNotMatch(page, /<ModelConfigPage/);
  assert.match(page, /<SidebarRunSettingsRow[\s\S]*?onEdit=\{editRunSettings\}/);
  // Without a composer there is no picker to open, so the sidebar must stay.
  assert.match(
    page,
    /if \(!composerModelChipShown\(\)\) \{\s*toast\.info\(translate\("runSettings\.modelRow\.pickerHidden"\)\);\s*return;/,
  );
});

test("the picker edits the chat's model live, so nothing it shows or loads can go stale", () => {
  // Opening stores only that the page is open, never the model it describes.
  const open = page.slice(
    page.indexOf("const editRunSettings = useCallback("),
    page.indexOf("const handleEject = useCallback("),
  );
  assert.match(open, /setEditingRunSettings\(true\)/);
  assert.doesNotMatch(open, /getState\(\)|residentRunSettings|failedRunSettings|onRun/);
  assert.match(page, /runSettings: editingRunSettings \? runSettings : null,/);
  assert.match(picker, /const configTarget = runSettings\?\.target \?\? pickedConfigTarget;/);
  assert.match(picker, /\{\.\.\.runSettings\}\s*onRun=[\s\S]*?runSettings\.onRun\(config, isDiffusion\);/);
});

test("a loaded and a failed model keep the settings keys and load path the sidebar used", () => {
  assert.match(
    page,
    /target: residentModelConfigTarget\(\{[\s\S]*?onRun: handleReloadActiveModel,\s*loadedConfig: activeModelConfig,/,
  );
  assert.match(
    page,
    /const keyed = settingsKeyedPick\(id, meta\);[\s\S]*?onRun: handleLoadFailedModel,[\s\S]*?initialConfig: editingRunSettings\s*\? failedLoadInitialConfig\(id, meta\.ggufVariant\)\s*: null,[\s\S]*?\}, \[failedModelLoad, handleLoadFailedModel, editingRunSettings\]\);/,
  );
});

test("Tools and Retrieval sit above Preset and Sampling in the sidebar", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  const tools = sheet.indexOf('label={t("runSettings.sections.tools")}');
  const retrieval = sheet.indexOf('label={t("runSettings.sections.retrieval")}');
  const preset = sheet.indexOf('label={t("runSettings.sections.preset")}');
  const sampling = sheet.indexOf('label={t("runSettings.sections.sampling")}');
  assert.ok(tools > 0 && retrieval > tools);
  assert.ok(preset > retrieval && sampling > preset);
});

test("the sidebar names the model only after a failed load", () => {
  assert.match(
    page,
    /modelConfig=\{[\s\S]*?runSettings && runSettings === failedRunSettings \?[\s\S]*?failed=\{true\}/,
  );
});
