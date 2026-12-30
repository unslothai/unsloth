// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_MODEL_PICKER_SIZE,
  isDefaultModelPickerSize,
  normalizeModelPickerSize,
  MODEL_PICKER_SIZE_KEY,
} from "../src/features/settings/stores/model-picker-size-store.ts";
import { readSrc } from "./helpers/kit.ts";

test("stored picker sizes are clamped and snapped, and anything else reads as Auto", () => {
  assert.deepEqual(normalizeModelPickerSize(null), DEFAULT_MODEL_PICKER_SIZE);
  assert.deepEqual(
    normalizeModelPickerSize({ width: 703, height: 5000, scale: 112 }),
    { width: 700, height: 1100, scale: 110 },
  );
  assert.deepEqual(
    normalizeModelPickerSize({ width: 10, height: "tall", scale: Number.NaN }),
    { width: 360, height: null, scale: 100 },
  );
  assert.ok(
    !isDefaultModelPickerSize({ width: null, height: null, scale: 90 }),
  );
});

test("the section's Reset covers its monochrome icons switch too", () => {
  const section = readSrc(
    "features/settings/components/model-picker-size-controls.tsx",
  );
  assert.match(
    section,
    /pristine=\{isDefaultModelPickerSize\(size\) && !monochrome\}/,
  );
  assert.match(
    section,
    /onReset=\{\(\) => \{\s*reset\(\);\s*setMonochrome\(false\);/,
  );
});

test("Reset all local preferences clears the picker size", () => {
  assert.ok(
    readSrc("features/settings/tabs/general-tab.tsx").includes(
      `"${MODEL_PICKER_SIZE_KEY}"`,
    ),
  );
});
