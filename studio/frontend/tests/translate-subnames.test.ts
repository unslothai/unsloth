// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  nameInsideName,
  restOfName,
  spellingInsideName,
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

test("the rest of a name is the words around the part that opens or closes it", () => {
  assert.equal(restOfName("Way", "Devin Way"), "Devin");
  assert.equal(restOfName("Devin", "Devin Way"), "Way");
  assert.equal(restOfName("Victoria", "Lake Victoria"), "Lake");
  assert.equal(restOfName("Picard", "Jean-Luc Picard"), "Jean-Luc");
  assert.equal(restOfName("Ronald", "John Ronald Tolkien"), null);
  assert.equal(restOfName("Way", "Waylon Park"), null);
});

test("the part's spelling is what the rest's own spelling leaves behind", () => {
  assert.equal(spellingInsideName("डेविन वे", "डेविन", 1), "वे");
  assert.equal(spellingInsideName("डेविन वे", "वे", 1), "डेविन");
  assert.equal(spellingInsideName("Жан-Люк Пикар", "Жан-Люк", 1), "Пикар");
  // Word order flips in Hindi: Lake Victoria is Victoria Lake.
  assert.equal(spellingInsideName("विक्टोरिया झील", "झील", 1), "विक्टोरिया");
  // Partly kept: the caller rejects Delhi as an unchanged spelling.
  assert.equal(spellingInsideName("Nueva Delhi", "Nueva", 1), "Delhi");
});

test("no correspondence derives nothing rather than a wrong part", () => {
  // Spanish puts a preposition before London: what is left is not just the name.
  assert.equal(spellingInsideName("Puente de Londres", "Puente", 1), null);
  assert.equal(spellingInsideName("Жан-Люк Пикар", "Пикар", 2), null);
  // Same word count is not alignment: झील is "lake", not Victoria.
  assert.equal(spellingInsideName("विक्टोरिया झील", "लेक", 1), null);
  // No spaces to slice by: 德文韦 covers both words at once.
  assert.equal(spellingInsideName("德文韦", "德文", 1), null);
  // The rest's spelling sits in the middle, so what is left is not one run.
  assert.equal(spellingInsideName("ए डेविन बी", "डेविन", 1), null);
  // Common-word reading of the rest: रास्ता is not in the full spelling.
  assert.equal(spellingInsideName("डेविन वे", "रास्ता", 1), null);
  assert.equal(spellingInsideName("डेविन", "डेविन", 1), null);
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
