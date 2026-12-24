// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { replacedModelDefaultEdits } from "../src/features/training/lib/model-defaults-edit-policy.ts";

import { readSrc } from "./helpers/kit.ts";

// Qwen3-0.6B's defaults, then a GGUF base's, as on the Train page.
const first = { maxSteps: 30, batchSize: 2, gradientAccumulation: 4, contextLength: 1024, learningRate: 5e-5 };
const next = { maxSteps: 30, batchSize: 2, gradientAccumulation: 4, contextLength: 2048, learningRate: 2e-4 };

test("values the user edited that the next model's defaults overwrite are named", () => {
  const current = { ...first, contextLength: 512, learningRate: 1e-4 };
  assert.deepEqual(replacedModelDefaultEdits(first, current, next), [
    "contextLength",
    "learningRate",
  ]);
});

test("untouched defaults, kept values and a first pick are not reported", () => {
  assert.deepEqual(replacedModelDefaultEdits(first, { ...first }, next), []);
  // Edited, but the next model's default is the same value: nothing is lost.
  assert.deepEqual(
    replacedModelDefaultEdits(first, { ...first, contextLength: 2048 }, next),
    [],
  );
  assert.deepEqual(replacedModelDefaultEdits(null, { ...first, maxSteps: 60 }, next), []);
});

test("the training store tells the user when a model pick replaces their edits", () => {
  const src = readSrc("features/training/stores/training-config-store.ts");
  assert.match(src, /replacedModelDefaultEdits\(/);
  assert.match(src, /translate\("studio\.params\.modelDefaultsReplacedEdits"/);
  assert.match(src, /previousDefaults:\s*\n?\s*selectionChanged && previousModel \? _lastAppliedModelDefaults : null/);
});
