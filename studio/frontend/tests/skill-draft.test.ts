// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { freeSkillName, nameAsTyped, parseSkillDraft } from "../src/features/chat/utils/skill-draft.ts";

test("a draft is read from what small models write, and gets a free name", () => {
  assert.deepEqual(parseSkillDraft('```\n---\n**Name:** Café Notes!\nExample: "Go"\n---\n## Instructions:\n1. Ask.\n```', "Take notes"), {
    name: "cafe-notes", description: "Take notes", example: "Go", instructions: "1. Ask.",
  });
  assert.equal(parseSkillDraft("1. Ask.", "Plan my trips well please").name, "plan-my-trips-well");
  assert.match(parseSkillDraft("name: a\n---\nUse:\n```\nx\n```", "a").instructions, /x\n```$/);
  assert.equal(parseSkillDraft("name: 旅行", "旅行").name, "my-skill");
  assert.equal(freeSkillName("notes", new Set(["notes", "notes-2"])), "notes-3");
});

test("a name takes its allowed form while it is typed", () => {
  assert.equal(nameAsTyped("My Weekly_Report "), "my-weekly-report-");
});
