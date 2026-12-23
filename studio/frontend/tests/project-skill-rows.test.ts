// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { skillMentionNames } from "../src/features/chat/api/skill-tools.ts";
import { projectSkillRows } from "../src/features/chat/utils/project-skill-rows.ts";

const skill = (name: string, enabled = true, extra = {}) => ({ name, description: name, enabled, valid: true, shadowed: false, ...extra });

test("a project's switches win, the rest follow Settings, and the folder's skill hides yours", () => {
  const yours = [skill("api"), skill("ui", false), skill("shared", false), skill("broken", false, { valid: false })];
  const rows = projectSkillRows(yours, [skill("shared")], { api: false, ui: true });
  assert.deepEqual(
    rows.map(({ name, on, chosen, fromFolder }) => [name, on, chosen, fromFolder]),
    [["shared", true, false, true], ["api", false, true, false], ["ui", true, true, false]],
  );
  assert.deepEqual(projectSkillRows(yours, [], {}).map(({ on }) => on), [true, false, false]);
});

test("every @name in a message is read, not an email", () => {
  assert.deepEqual(skillMentionNames("@api then @ui, not a@b.c"), ["api", "ui"]);
});
