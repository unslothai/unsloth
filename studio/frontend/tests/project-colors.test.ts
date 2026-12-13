// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  PROJECT_COLORS,
  isProjectColor,
  normalizeProjectColor,
} from "../src/features/chat/utils/project-colors.ts";

test("preset palette entries are valid hex accents", () => {
  assert.ok(PROJECT_COLORS.length >= 6);
  for (const color of PROJECT_COLORS) {
    assert.equal(isProjectColor(color), true, color);
    assert.equal(normalizeProjectColor(color), color);
  }
});

test("normalisation lowercases and rejects junk", () => {
  assert.equal(normalizeProjectColor("#E5484D"), "#e5484d");
  assert.equal(normalizeProjectColor("red"), null);
  assert.equal(normalizeProjectColor("#fff"), null);
  assert.equal(normalizeProjectColor("#12345g"), null);
  assert.equal(normalizeProjectColor(""), null);
  assert.equal(normalizeProjectColor(null), null);
  assert.equal(normalizeProjectColor(undefined), null);
  assert.equal(normalizeProjectColor(42), null);
});
