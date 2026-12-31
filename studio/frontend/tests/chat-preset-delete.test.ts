// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { defaultInferenceParams, getDeletablePreset } = await import(
  "../src/features/chat/presets/preset-policy.ts"
);

test("Delete only targets the selected custom preset while its name is visible", () => {
  const writer = { name: "Writer", params: defaultInferenceParams };
  const editor = { name: "Editor", params: defaultInferenceParams };
  const saved = [writer, editor];
  for (const typed of ["Writer", "", "  ", "editor", "New preset", "Default"]) {
    assert.equal(getDeletablePreset(saved, "Editor", typed), null);
  }
  assert.equal(getDeletablePreset(saved, "Editor", " Editor "), editor);
  assert.equal(getDeletablePreset(saved, "Writer", "Writer"), writer);
  assert.equal(getDeletablePreset(saved, "Default", "Default"), null);
  assert.equal(getDeletablePreset([writer], "Editor", "Editor"), null);
});
