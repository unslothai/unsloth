// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  editedNegative,
  negativeFromRecord,
  negativeFromStored,
  requestedNegative,
  shownNegative,
  storedNegative,
} from "../src/lib/negative-prompt-choice.ts";

const page = readFileSync(new URL("../src/features/video/video-page.tsx", import.meta.url), "utf8");
const TEXT = "模型的文本";

test("an untouched field shows the model's text and follows the next model", () => {
  assert.equal(shownNegative(null, TEXT), TEXT);
  assert.equal(shownNegative(null, ""), "");
  assert.equal(requestedNegative(null), undefined);
});

test("a cleared field stays cleared, also after a reload, and asks for none", () => {
  const cleared = editedNegative("", TEXT);
  assert.equal(shownNegative(cleared, TEXT), "");
  assert.equal(requestedNegative(cleared), "");
  const reloaded = negativeFromStored(JSON.parse(JSON.stringify(storedNegative(cleared))));
  assert.equal(shownNegative(reloaded, TEXT), "");
});

test("a field cleared while guidance hides the model's text stays cleared", () => {
  const cleared = editedNegative("", "", TEXT);
  assert.equal(shownNegative(cleared, TEXT), "");
  assert.equal(requestedNegative(cleared), "");
  assert.equal(editedNegative(TEXT, "", TEXT), TEXT);
  for (const file of ["images/images-page.tsx", "video/video-page.tsx"]) {
    const source = readFileSync(new URL(`../src/features/${file}`, import.meta.url), "utf8");
    assert.ok(source.includes("editedNegative(value, modelNegative, familyNegative)"), file);
  }
});

test("an edited text wins, and typing the model's text again unpins it", () => {
  assert.equal(shownNegative(editedNegative("rain", TEXT), "another"), "rain");
  assert.equal(requestedNegative(" rain "), "rain");
  assert.equal(editedNegative(TEXT, TEXT), null);
  assert.equal(editedNegative("", ""), null);
});

test("a recipe stored before there was a default text counts as untouched", () => {
  assert.equal(negativeFromStored({ negativePrompt: "" }), null);
  assert.equal(negativeFromStored({ negativePrompt: "", negativeCleared: null }), null);
  assert.equal(negativeFromStored({ negativePrompt: "rain" }), "rain");
});

test("Restore gives back what the clip was made with", () => {
  assert.equal(negativeFromRecord("rain", true), "rain");
  assert.equal(negativeFromRecord("", true), "");
  assert.equal(shownNegative(negativeFromRecord(undefined, true), TEXT), "");
  assert.equal(negativeFromRecord(null, false), null);
});

test("the Video page shows the model's text only where it acts", () => {
  assert.ok(/modelNegative = !hosted && usesNegativePrompt\(guidance\) \? familyNegative : ""/.test(page));
  assert.ok(/value=\{shownNegative\(negativeChoice, modelNegative\)\}/.test(page));
});
