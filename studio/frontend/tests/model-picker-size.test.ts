// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_MODEL_PICKER_SIZE,
  isDefaultModelPickerSize,
  normalizeModelPickerSize,
} from "../src/features/settings/stores/model-picker-size-store.ts";
import { readSrc } from "./helpers/kit.ts";

test("stored picker sizes are clamped and snapped, and anything else reads as Auto", () => {
  assert.deepEqual(normalizeModelPickerSize(null), DEFAULT_MODEL_PICKER_SIZE);
  assert.deepEqual(normalizeModelPickerSize("big"), DEFAULT_MODEL_PICKER_SIZE);
  assert.deepEqual(
    normalizeModelPickerSize({ width: 703, height: 5000, scale: 112 }),
    { width: 700, height: 1100, scale: 110 },
  );
  assert.deepEqual(
    normalizeModelPickerSize({ width: 10, height: "tall", scale: Number.NaN }),
    { width: 360, height: null, scale: 100 },
  );
  assert.ok(isDefaultModelPickerSize(DEFAULT_MODEL_PICKER_SIZE));
  assert.ok(
    !isDefaultModelPickerSize({ width: null, height: null, scale: 90 }),
  );
});

test("the picker size sliders live in Settings > Chat", () => {
  const tab = readSrc("features/settings/tabs/chat-tab.tsx");
  assert.match(tab, /<ModelPickerSizeSection \/>/);
  const controls = readSrc(
    "features/settings/components/model-picker-size-controls.tsx",
  );
  for (const key of ["width", "height", "scale"]) {
    assert.match(controls, new RegExp(`MODEL_PICKER_SIZE_RANGE\\.${key}\\b`));
  }
});
