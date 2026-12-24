// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { skillToolNames } from "../src/features/chat/api/skill-tools.ts";

const enabled = { name: "guided", valid: true, shadowed: false, enabled: true };

test("Code on offers both skill tools for any usable skill", () => {
  assert.deepEqual(skillToolNames([enabled], true, []), ["read_skill", "create_skill"]);
});

test("Code off keeps a plain chat out of the tool loop (#11671)", () => {
  assert.deepEqual(skillToolNames([enabled], false, []), []);
  assert.deepEqual(skillToolNames([enabled], false, ["what is guided?"]), []);
  // not a mention: no whitespace before @, or the name is not spec-shaped.
  assert.deepEqual(skillToolNames([enabled], false, ["mail me@guided"]), []);
  assert.deepEqual(skillToolNames([enabled], false, ["@Guided"]), []);
  // the backend would not preload these, so they must not open the loop either.
  assert.deepEqual(skillToolNames([enabled], false, ["use @guided!!"]), []);
  assert.deepEqual(skillToolNames([enabled], false, ["use @guided]"]), []);
  assert.deepEqual(skillToolNames([enabled], false, ["use @guided."]), ["read_skill"]);
});

test("Code off still reads a skill the user @mentions, but never creates one", () => {
  assert.deepEqual(skillToolNames([enabled], false, ["use @guided please"]), ["read_skill"]);
  // an earlier mention keeps it readable because preloaded SKILL.md is not replayed.
  assert.deepEqual(skillToolNames([enabled], false, ["@guided", "and now?"]), ["read_skill"]);
});

test("Code off offers read_skill once another tool already opens the loop", () => {
  assert.deepEqual(skillToolNames([enabled], false, [], true), ["read_skill"]);
  assert.deepEqual(skillToolNames([{ ...enabled, enabled: false }], false, [], true), []);
  assert.deepEqual(skillToolNames([{ ...enabled, user_invocable: false }], false, [], true), []);
});

test("a mention of an unusable or unknown skill offers nothing with Code off", () => {
  for (const skill of [
    { ...enabled, enabled: false },
    { ...enabled, shadowed: true },
    { ...enabled, valid: false },
  ]) {
    assert.deepEqual(skillToolNames([skill], false, ["@guided"]), []);
  }
  assert.deepEqual(skillToolNames([enabled], false, ["@someone-else"]), []);
});

test("an agent-only skill keeps read_skill with Code on, but its @name opens nothing with Code off", () => {
  const agentOnly = { ...enabled, user_invocable: false };
  assert.deepEqual(skillToolNames([agentOnly], true, []), ["read_skill", "create_skill"]);
  assert.deepEqual(skillToolNames([agentOnly], false, ["@guided"]), []);
  assert.deepEqual(skillToolNames([{ ...enabled, user_invocable: true }], false, ["@guided"]), [
    "read_skill",
  ]);
});

test("naming a skill offers create_skill before any skill exists", () => {
  assert.deepEqual(skillToolNames([], true, ["Save this as a skill", "thanks"]), ["create_skill"]);
  assert.deepEqual(skillToolNames([], true, ["he is skillful"]), []);
  assert.deepEqual(skillToolNames([], false, ["save this as a skill"]), []);
});

test("Code alone offers nothing without a usable skill", () => {
  assert.deepEqual(skillToolNames([], true, ["@guided"]), []);
  assert.deepEqual(skillToolNames([{ ...enabled, enabled: false }], true, []), []);
  assert.deepEqual(skillToolNames([{ ...enabled, shadowed: true }], true, []), []);
  assert.deepEqual(skillToolNames([{ ...enabled, valid: false }], true, []), []);
});
