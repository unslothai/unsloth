// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { guidanceNote, negativePromptHint, usesNegativePrompt } from "../src/features/video/guidance-notes.ts";

const page = readFileSync(new URL("../src/features/video/video-page.tsx", import.meta.url), "utf8");

test("a negative prompt counts only above guidance 1", () => {
  assert.equal(usesNegativePrompt(1), false);
  assert.equal(usesNegativePrompt(0), false);
  assert.equal(usesNegativePrompt(1.5), true);
  // assert.ok, not assert.match: a failure must not print the whole page.
  assert.ok(/usesNegativePrompt\(guidance\)\s*\?\s*negativePrompt\.trim\(\)/.test(page));
});

test("a distilled model says so, the full model does not", () => {
  assert.match(negativePromptHint(1), /no effect/);
  assert.match(negativePromptHint(3), /above 1/);
  assert.match(negativePromptHint(undefined), /above 1/);
  assert.equal(guidanceNote(1, 1), null);
  assert.match(guidanceNote(1, 3) ?? "", /guidance 1/);
  assert.equal(guidanceNote(3, 7), null);
  assert.equal(guidanceNote(null, 7), null);
  assert.ok(!page.includes("guidance is above 0"));
});
