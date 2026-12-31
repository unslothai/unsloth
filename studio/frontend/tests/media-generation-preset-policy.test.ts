// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_PRESET_NAME,
  closestDurationIndex,
  closestResolutionIndex,
  getBuiltinVariantName,
  shouldApplyModelDefaults,
  storedByUntouchedPage,
} from "../src/features/generation-presets/preset-policy.ts";

test("saving over Default creates a protected custom variant", () => {
  const used = new Set(["Default", "Default 1", "Portrait"]);
  assert.equal(getBuiltinVariantName(used), "Default 2");
});

test("video resolution mapping prioritizes aspect before area", () => {
  const options: [number, number][] = [
    [1024, 1024],
    [1216, 704],
    [704, 1216],
  ];
  assert.equal(closestResolutionIndex(options, 1920, 1080), 1);
  assert.equal(closestResolutionIndex(options, 1080, 1920), 2);
});

test("video duration mapping uses the closest supported temporal lattice", () => {
  const options = [
    { seconds: 1.04 },
    { seconds: 2.08 },
    { seconds: 3.12 },
    { seconds: 5.2 },
  ];
  assert.equal(closestDurationIndex(options, 4.9), 3);
  assert.equal(closestDurationIndex(options, 2.4), 1);
});

test("a stored recipe owns only the first model-default seed", () => {
  assert.equal(shouldApplyModelDefaults(false, true), false);
  assert.equal(shouldApplyModelDefaults(false, false), true);
  assert.equal(shouldApplyModelDefaults(true, true), true);
});

test("a preset selected while the model loaded outranks that load's defaults", () => {
  assert.equal(shouldApplyModelDefaults(true, false, true), false);
  assert.equal(shouldApplyModelDefaults(true, true, true), false);
  assert.equal(shouldApplyModelDefaults(true, false, false), true);
});

test("what an untouched page stored by itself does not count as a stored recipe", () => {
  const empty = { width: 768, height: 512, steps: 8, guidance: 1, flowShift: null, negativePrompt: "" };
  const stored = { negativePrompt: "", steps: 8, guidance: 1, flowShift: null, width: 768, height: 512 };
  const at = (params: object, activePreset = DEFAULT_PRESET_NAME) =>
    storedByUntouchedPage({ activePreset, currentParams: params as typeof empty }, empty);
  assert.equal(at(stored), true);
  assert.equal(at({ ...stored, steps: 12 }), false);
  assert.equal(at({ ...stored, width: 832, height: 480 }), false);
  assert.equal(at(stored, "Mine"), false);
});
