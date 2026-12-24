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
  assert.match(
    page,
    /handOffRunSettings\(\s*\{\s*\.\.\.residentRunSettingsTarget,[\s\S]*?nativePathToken: resident\.activeNativePathToken \?\? undefined,[\s\S]*?\},\s*\(config\) => handleReloadActiveModel\(config, resident\),\s*\{ isDiffusion: activeModelIsDiffusion, loadedConfig: activeModelConfig \},/,
  );
  // The load id and path token are read on open, or a model loaded meanwhile reloads under this one's name.
  assert.match(
    page,
    /const editResidentRunSettings = useCallback\(\(\) => \{\s*if \(residentRunSettingsTarget\) \{\s*const resident = useChatRuntimeStore\.getState\(\);/,
  );
  const reload = page.slice(
    page.indexOf("const handleReloadActiveModel = useCallback("),
    page.indexOf("const handleLoadFailedModel = useCallback("),
  );
  assert.doesNotMatch(reload, /useChatRuntimeStore\.getState\(\)/);
  // Without a composer there is no picker to open, so the sidebar must stay.
  assert.match(
    page,
    /if \(!composerModelChipShown\(\)\) \{\s*toast\.info\(translate\("runSettings\.modelRow\.pickerHidden"\)\);\s*return;\s*\}\s*setOwnedConfigRequest\(\{/,
  );
  // A failed load keeps its diffusion flag and the legacy-keyed settings the embedded page seeded.
  assert.match(
    page,
    /handOffRunSettings\(failedRunSettingsTarget, handleLoadFailedModel, \{\s*isDiffusion: failedModelLoad\?\.meta\.isDiffusion,\s*initialConfig: failedModelLoad\s*\?\s*failedLoadInitialConfig\(/,
  );
  assert.match(page, /setOwnedConfigRequest\(\{[\s\S]*?target,\s*onRun,\s*\.\.\.seed,\s*\}\)/);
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
  // A displaced model still shows the settings it was running with, not its saved ones.
  assert.match(
    picker,
    /const configLoaded =\s*\(configResident \? source\?\.activeModelConfig : configSeed\?\.loadedConfig\) \?\? null;/,
  );
  assert.match(picker, /loadedConfig=\{configLoaded\}\s*resident=\{configResident\}/);
  // The runtime store then describes the other model: its template must not be offered as this one's.
  assert.match(
    readSrc("features/model-picker/components/model-config-page.tsx"),
    /const isActiveModel = resident && loadedConfig != null;/,
  );
  assert.match(picker, /isDiffusion=\{configSeed\?\.isDiffusion\}/);
  assert.match(picker, /initialConfig=\{\s*configSeed\?\.initialConfig \?\?/);
  // A plain open or a row's gear must not inherit a previous handoff's loader or seed.
  assert.ok((picker.match(/setConfigSeed\(null\)/g) ?? []).length >= 2);
  const resets = picker.match(/setConfigRun\(null\)/g) ?? [];
  assert.ok(resets.length >= 2);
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
