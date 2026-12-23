// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const read = (path: string) => readFile(new URL(path, import.meta.url), "utf8");
const PILL = await read("../src/features/chat/mcp-composer-button.tsx");
const ROWS = await read("../src/features/chat/skills-menu-rows.tsx");
const THREAD = await read("../src/components/assistant-ui/thread.tsx");
const SHARED = await read("../src/features/chat/shared-composer.tsx");

test("one Apps & skills pill in both composers, shown while either is on", () => {
  assert.match(PILL, /\{mcpEnabledForChat \|\| skillsOn \|\| menuOpen \? \(/);
  assert.match(THREAD, /<AppsSkillsComposerButton side=\{effectiveMenuSide\} \/>/);
  assert.match(SHARED, /<AppsSkillsComposerButton side="top" \/>/);
  for (const source of [THREAD, SHARED]) {
    assert.match(source, /mcp: \(\s*<PlusAppsSkillsSubmenu/);
    assert.doesNotMatch(source, /ChatSkillsDialog/);
  }
});

test("its X turns both off, and ticking a skill turns skills back on", () => {
  assert.match(PILL, /void setMcpEnabledForChat\(false\);\s*setSkillsOn\(false\);/);
  assert.match(ROWS, /const ticked = skillsOn && skill\.enabled;/);
  assert.match(ROWS, /void toggle\(skill\.name, !ticked\);/);
  assert.match(ROWS, /await setSkillEnabled\(name, enabled\);\s*if \(enabled\) setSkillsOn\(true\);/);
  assert.match(ROWS, /skills\.filter\(\(skill\) => skill\.valid && !skill\.shadowed\)/);
});

test("an unset skills switch follows whether any skill is ticked", async () => {
  const { skillsSwitchedOn } = await import("../src/features/chat/stores/skills-switch-store.ts");
  assert.equal(skillsSwitchedOn(null, 0), false);
  assert.equal(skillsSwitchedOn(null, 2), true);
  assert.equal(skillsSwitchedOn(true, 0), true);
  assert.equal(skillsSwitchedOn(false, 2), false);
});

test("Skills switched off sends no skill tools, and ticking a skill switches it back on", async () => {
  const ADAPTER = await read("../src/features/chat/api/chat-adapter.ts");
  const API = await read("../src/features/chat/api/skills-api.ts");
  assert.match(ADAPTER, /useSkillsSwitchStore\.getState\(\)\.on === false \? \[\] : getSkillsSnapshot\(\)\.skills/);
  assert.match(API, /if \(updated\.enabled\) \{\s*useSkillsSwitchStore\.getState\(\)\.setOn\(true\);/);
});

test("an unset switch is pinned before a change can untick, delete or bulk-disable the last skill", async () => {
  const API = await read("../src/features/chat/api/skills-api.ts");
  for (const fn of ["setSkillEnabled", "setAllSkillsEnabled", "deleteSkill"]) {
    assert.match(API, new RegExp(`export async function ${fn}\\([\\s\\S]*?\\{\\s*pinSkillsSwitch\\(\\);`));
  }
  assert.match(API, /if \(on !== null\) \{\s*return;\s*\}\s*setOn\(\s*snapshot\.skills\.some\(/);
});

test("skill @mentions are offered only while Skills is on, in both composers", () => {
  for (const source of [THREAD, SHARED]) {
    assert.match(source, /usePlusSkillMatches\(\s*query,[\s\S]*?skillsSwitchOn && \(supportsTools \|\| !modelLoaded\),[\s\S]*?supportsTools \|\| !modelLoaded,?\s*\)/);
  }
});
