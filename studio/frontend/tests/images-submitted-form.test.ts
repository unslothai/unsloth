// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { submittedForm } from "../src/features/images/lib/submitted-form.ts";

const atPress = { prompt: "a red kite", steps: 9, width: 1024, referenceImages: ["kite.png"] };

test("a picture that waits for its model is drawn from the form at the press, not from the next one", () => {
  const next = { prompt: "a blue ship", steps: 3, width: 640, referenceImages: ["ship.png"] };
  assert.deepEqual(submittedForm({ atPress, meanwhile: next }, next), atPress);
  assert.equal(submittedForm({ atPress, meanwhile: { ...atPress, prompt: "" } }, { ...atPress, prompt: "" }).prompt, "a red kite");
});

test("what the page sets when the model is ready stays, unless the person had changed that field", () => {
  assert.deepEqual(submittedForm({ atPress, meanwhile: atPress }, { ...atPress, steps: 4, width: 512 }), { ...atPress, steps: 4, width: 512 });
  const meanwhile = { ...atPress, prompt: "a blue ship", steps: 3 };
  assert.deepEqual(submittedForm({ atPress, meanwhile }, { ...meanwhile, width: 512 }), { ...atPress, width: 512 });
});
