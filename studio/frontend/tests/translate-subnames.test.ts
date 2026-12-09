// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  nameInsideName,
  spellingInsideName,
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

test("the surname spelling is the matching part of the full name spelling", () => {
  assert.equal(
    spellingInsideName("Way", [
      { source: "Devin Way", target: "डेविन वे" },
    ]),
    "वे",
  );
  assert.equal(
    spellingInsideName("Picard", [
      { source: "Jean-Luc Picard", target: "Жан-Люк Пикар" },
    ]),
    "Пикар",
  );
  assert.equal(
    spellingInsideName("Devin", [
      { source: "Devin Way", target: "डेविन वे" },
    ]),
    "डेविन",
  );
});

test("an unaligned spelling derives nothing rather than a wrong part", () => {
  // No spaces to slice by: 德文韦 covers both words at once.
  assert.equal(
    spellingInsideName("Way", [{ source: "Devin Way", target: "德文韦" }]),
    null,
  );
  assert.equal(
    spellingInsideName("Way", [
      { source: "Devin Way", target: "डेविन वे जीते" },
    ]),
    null,
  );
  assert.equal(
    spellingInsideName("Way", [{ source: "Waylon Park", target: "वेलेन पार्क" }]),
    null,
  );
  assert.equal(spellingInsideName("Way", []), null);
});
