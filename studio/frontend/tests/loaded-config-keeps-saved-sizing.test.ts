// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { withSavedSizing } = await import(
  "../src/features/model-picker/model-config/loaded-config-sizing.ts"
);
const { DEFAULT_PER_MODEL_CONFIG } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);

const saved = {
  ...DEFAULT_PER_MODEL_CONFIG,
  maxSeqLength: 200_000,
  nParallel: 4,
  kvCacheDtype: "q8_0",
};
const apiLoaded = { ...DEFAULT_PER_MODEL_CONFIG, kvCacheDtype: "q8_0" };

test("a load this tab did not make keeps the saved context and slots in the editor", () => {
  const draft = withSavedSizing(apiLoaded, saved);
  assert.equal(draft.maxSeqLength, 200_000);
  assert.equal(draft.customContextLength, null);
  assert.equal(draft.nParallel, 4);
});

test("a live pin or slot count still wins, and nothing saved means the live load", () => {
  const live = { ...apiLoaded, customContextLength: 32_768, nParallel: 2 };
  const draft = withSavedSizing(live, saved);
  assert.equal(draft.customContextLength, 32_768);
  assert.equal(draft.maxSeqLength, null);
  assert.equal(draft.nParallel, 2);
  assert.equal(withSavedSizing(apiLoaded, null), apiLoaded);
});

test("a one-time load's own Auto sizing is not replaced by the pinned set's", () => {
  assert.equal(withSavedSizing(apiLoaded, saved, apiLoaded), apiLoaded);
  const otherOnce = { ...apiLoaded, customContextLength: 8_192 };
  assert.equal(withSavedSizing(apiLoaded, saved, otherOnce).maxSeqLength, 200_000);
});

test("the loaded model's editor seeds from the merge, so Load and Save cannot blank the row", () => {
  const page = readSrc(
    "features/model-picker/components/model-config-page.tsx",
  );
  assert.match(
    page,
    /config: withSavedSizing\(\s*loadedConfig,\s*resolved\.remembered \? resolved\.config : null,\s*getRunSettingsLoadedOnce\(configId, target\.ggufVariant\)\?\.sent \?\? null,\s*\)/,
  );
});
