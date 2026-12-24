// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  formatLimit,
  parseLimit,
} from "../src/features/settings/lib/download-limit-units.ts";

test("download limits default to MB/s and save in Mbit/s", () => {
  assert.equal(formatLimit(32), "4");
  assert.equal(parseLimit("4"), 32);
  assert.equal(formatLimit(1, "MB/s"), "0.125");
  assert.equal(parseLimit("0.125", "MB/s"), 1);
  assert.equal(formatLimit(32, "Mbit/s"), "32");
  assert.equal(parseLimit("32", "Mbit/s"), 32);
});

test("blank and zero clear the limit while invalid input cannot clear it", () => {
  assert.equal(formatLimit(null), "");
  assert.equal(parseLimit(""), null);
  assert.equal(parseLimit("0"), null);
  for (const draft of ["-1", "NaN", "1e309"]) {
    assert.ok(Number.isNaN(parseLimit(draft)));
  }
});
