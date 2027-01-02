// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { keepLoneNumber } from "../src/lib/lone-number.ts";

test("a reply that is only a number and a period stays text", () => {
  assert.equal(keepLoneNumber("4417."), "4417\\.");
  assert.equal(keepLoneNumber(" 12)\n"), " 12\\)\n");
});

test("lists and other text are left alone", () => {
  for (const text of ["1. one", "1.\n2. two", "4417", "It is 4417.", "3.5", ""]) {
    assert.equal(keepLoneNumber(text), text);
  }
});
