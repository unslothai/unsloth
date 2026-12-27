// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const read = (path: string) => readFile(new URL(path, import.meta.url), "utf8");
const THREAD = await read("../src/components/assistant-ui/thread.tsx");
const MCP = await read("../src/features/chat/mcp-composer-button.tsx");
const SHARED = await read("../src/features/chat/shared-composer.tsx");

test("MCP and Skills are separate menu rows and separate pills, in both composers", () => {
  for (const source of [THREAD, SHARED]) {
    assert.match(source, /<PlusMcpSubmenu/);
    assert.match(source, /skills: <PlusSkillsSubmenu/);
    assert.match(source, /<McpComposerButton side=[^>]*>\s*<SkillsComposerButton side=/);
  }
  assert.match(MCP, /return mcpEnabledForChat \? <McpPill side=\{side\} \/> : null;/);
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
  assert.match(ADAPTER, /useSkillsSwitchStore\.getState\(\)\.on === false \? \[\] : skills/);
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
    assert.match(source, /usePlusSkillMatches\(\s*query,[\s\S]*?skillsSwitchOn && \(supportsTools \|\| !modelLoaded\),[\s\S]*?supportsTools \|\| !modelLoaded,\s*search\.pasting,\s*\)/);
  }
});
