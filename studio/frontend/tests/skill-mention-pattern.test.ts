// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { skillMentionText } from "../src/components/assistant-ui/skill-mention-token.ts";
import { SKILL_MENTION_PATTERN } from "../src/features/chat/api/skill-tools.ts";

const names = (text: string): string[] =>
  [...text.matchAll(SKILL_MENTION_PATTERN)].map((match) => match[2] ?? "");

test("spec-shaped names at a word boundary are mentions", () => {
  assert.deepEqual(names("@probe-alpha"), ["probe-alpha"]);
  assert.deepEqual(names("use @probe-alpha."), ["probe-alpha"]);
  assert.deepEqual(names("(@probe-alpha), then @beta2!"), ["beta2"]);
  assert.deepEqual(names("@a @b9 x"), ["a", "b9"]);
  assert.deepEqual(names(`say "@probe-alpha"`), []);
  assert.deepEqual(names("first line\n@probe-alpha\tnext"), ["probe-alpha"]);
});

test("emails, underscores, uppercase and dangling hyphens are not mentions", () => {
  assert.deepEqual(names("mail foo@example.com"), []);
  assert.deepEqual(names("@example.com please"), []);
  // Digit-led names are valid per spec; the send path re-reads under a deadline.
  assert.deepEqual(names("meet @3pm"), ["3pm"]);
  assert.deepEqual(names("@probe_alpha"), []);
  assert.deepEqual(names("@Probe-Alpha"), []);
  assert.deepEqual(names("@probe-alpha-"), []);
  assert.deepEqual(names("@-probe"), []);
});

test("one trailing sentence mark, the same rule as the backend preload", () => {
  for (const text of [
    "@alpha.",
    "@alpha,",
    "@alpha;",
    "@alpha:",
    "@alpha!",
    "@alpha?",
    "@alpha)",
  ]) {
    assert.deepEqual(names(`${text} next`), ["alpha"], text);
  }
  for (const text of [
    "@alpha!!",
    "@alpha]",
    "@alpha).",
    "@alpha'",
    '@alpha"',
    "@alpha?!",
  ]) {
    assert.deepEqual(names(text), [], text);
  }
});

test("a name is at most 64 characters", () => {
  const sixtyFour = "a".repeat(64);
  assert.deepEqual(names(`@${sixtyFour}`), [sixtyFour]);
  assert.deepEqual(names(`@${sixtyFour}a`), []);
});

test("a + menu pick inserts a mention the send path reads", () => {
  assert.deepEqual(names(skillMentionText("", "probe-alpha")), ["probe-alpha"]);
  assert.deepEqual(names(skillMentionText("use", "probe-alpha")), [
    "probe-alpha",
  ]);
  assert.deepEqual(names(skillMentionText("first @beta2", "probe-alpha")), [
    "beta2",
    "probe-alpha",
  ]);
});
