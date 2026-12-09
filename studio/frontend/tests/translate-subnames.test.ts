// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  nameInsideName,
  spellingWithin,
} from "../src/features/translate/translate-names.ts";

test("a surname is inside its full name, a full name is not inside itself", () => {
  assert.equal(nameInsideName("Way", "Devin Way"), true);
  assert.equal(nameInsideName("Devin", "Devin Way"), true);
  assert.equal(nameInsideName("Picard", "Jean-Luc Picard"), true);
  assert.equal(nameInsideName("Devin Way", "Devin Way"), false);
  assert.equal(nameInsideName("Way", "Waylon Park"), false);
  assert.equal(nameInsideName("Luc Picard", "Jean-Luc Picard"), false);
  assert.equal(nameInsideName("Way", "Devin"), false);
});

test("a spelling sits within another when equal or as a word, a hyphenated piece or an unspaced run", () => {
  assert.equal(spellingWithin("Йорк", "Нью-Йорк"), true);
  assert.equal(spellingWithin("वे", "डेविन वे"), true);
  assert.equal(spellingWithin("约克", "纽约约克郡"), true);
  assert.equal(spellingWithin("ヨーク", "ニューヨーク"), true);
  assert.equal(spellingWithin("Ан", "Анна Каренина"), false);
  assert.equal(spellingWithin("रास्ता", "डेविन वे"), false);
  assert.equal(spellingWithin("Эверест", "Эверест"), true);
  assert.equal(spellingWithin("", "Нью-Йорк"), false);
});
