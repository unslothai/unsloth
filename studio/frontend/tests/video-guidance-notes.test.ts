// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fixedRecipeNote, guidanceNote, negativePromptHint, usesNegativePrompt } from "../src/features/video/guidance-notes.ts";

const page = readFileSync(new URL("../src/features/video/video-page.tsx", import.meta.url), "utf8");

test("a negative prompt counts only above guidance 1", () => {
  assert.equal(usesNegativePrompt(1), false);
  assert.equal(usesNegativePrompt(0), false);
  assert.equal(usesNegativePrompt(1.5), true);
  // assert.ok: a failure must not print the page.
  assert.ok(/usesNegativePrompt\(guidance\)\s*\?\s*requestedNegative\(negativeChoice\)/.test(page));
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

test("a model with a fixed recipe says that other values are set back", () => {
  const fixed = { steps: 3, guidance: 1, fixed_recipe: true };
  assert.equal(fixedRecipeNote(fixed, 3, 1), null);
  assert.match(fixedRecipeNote(fixed, 20, 1) ?? "", /3 steps at guidance 1/);
  assert.ok(fixedRecipeNote(fixed, 3, 5));
  assert.equal(fixedRecipeNote({ steps: 3, guidance: 1 }, 20, 5), null);
  assert.equal(fixedRecipeNote(undefined, 20, 5), null);
  assert.ok(/fixedNote && [^{]*\{\s*setSteps\(defaultSteps\);\s*setGuidance\(defaultGuidance\);\s*toast\.info/.test(page));
});
