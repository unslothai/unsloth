// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path: string) =>
  readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
const mentionsSource = read("components/assistant-ui/skill-mentions.tsx");

test("the task dialog exposes its skill suggestions as a linked combobox", () => {
  assert.ok(
    read("features/scheduled-tasks/task-dialog.tsx").includes(
      "useTextareaSkillMentions(",
    ),
  );
  for (const semantic of [
    'role: "combobox"',
    '"aria-controls": open ? listboxId : undefined',
    '"aria-activedescendant": activeOptionId',
    'role="listbox"',
    'role="option"',
    "aria-selected={index === highlighted}",
  ]) {
    assert.ok(mentionsSource.includes(semantic), semantic);
  }
});

test("both composers take @ mentions in the + menu, not a separate popover", () => {
  for (const file of [
    "components/assistant-ui/thread.tsx",
    "features/chat/shared-composer.tsx",
  ]) {
    const src = read(file);
    assert.doesNotMatch(
      src,
      /SkillMentionPopover|useTextareaSkillMentions/,
      file,
    );
    assert.match(
      src,
      /usePlusSkillMatches\(\s*query,[\s\S]*?skillsSwitchOn && \(supportsTools \|\| !modelLoaded\),[\s\S]*?supportsTools \|\| !modelLoaded,?\s*\)/,
      file,
    );
    assert.match(src, /<PlusSkillRows skills=\{skillMatches\}/, file);
    assert.match(src, /\(\) => setPlusMenuOpen\(true\),\n\s*\);/, file);
    assert.match(src, /data-tooltip-kbd="@"/, file);
  }
  assert.match(
    read("components/assistant-ui/plus-menu-skills.tsx"),
    /rankMentionSkills\(mentionableSkills\(skills\), query, MAX_SKILL_ROWS\)/,
  );
});

test("Tab picks the + menu's active row, as Enter does, only when there is one", () => {
  assert.match(
    read("components/assistant-ui/plus-menu-parts.tsx"),
    /event\.key === "Tab" && !event\.shiftKey && \(current \|\| query\)\) \{[\s\S]*?\(current \?\? list\[0\]\)\?\.click\(\);/,
  );
});

test("picking a skill in the + menu turns the Skills switch back on", () => {
  const rows = read("components/assistant-ui/plus-menu-skills.tsx");
  const select = rows.slice(rows.indexOf("onSelect={() => {"), rows.indexOf("setText(next);"));
  assert.match(select, /useSkillsSwitchStore\.getState\(\)\.on === false\) useSkillsSwitchStore\.getState\(\)\.setOn\(true\)/);
});
