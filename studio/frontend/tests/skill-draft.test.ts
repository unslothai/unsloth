// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { freeSkillName, parseSkillDraft, skillSlug } from "../src/features/chat/utils/skill-draft.ts";

test("a draft is read from the asked form and from what small models write instead", () => {
  const whole = { name: "trip-planner", description: "Plan trips.", example: "Plan two days", instructions: "1. Ask.\n2. Plan." };
  for (const text of [
    "name: trip-planner\ndescription: Plan trips.\nexample: Plan two days\n---\n1. Ask.\n2. Plan.",
    "```markdown\n---\n**Name:** Trip Planner\n**Description:** Plan trips.\nExample: \"Plan two days\"\n---\n\n## Instructions:\n1. Ask.\n2. Plan.\n```",
  ]) assert.deepEqual(parseSkillDraft(text, "plan trips"), whole);
  assert.deepEqual(parseSkillDraft("1. Ask.", "Plan my trips well please"), {
    name: "plan-my-trips-well", description: "Plan my trips well please", example: "", instructions: "1. Ask.",
  });
  assert.equal(parseSkillDraft("name: 旅行", "旅行を計画").name, "my-skill");
});

test("names are valid and free", () => {
  assert.equal(skillSlug("  Café -- Notes! "), "cafe-notes");
  assert.equal(freeSkillName("notes", new Set(["notes", "notes-2"])), "notes-3");
});
