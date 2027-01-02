// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  evalStepsForField,
  evalStepsFromField,
} from "../src/features/training/lib/eval-steps-field.ts";

// What Transformers does with eval_steps: a value below 1 is a fraction of the run, 1 is every step.
function stepsBetweenEvaluations(evalSteps: number, maxSteps: number): number {
  return evalSteps < 1 ? Math.ceil(maxSteps * evalSteps) : evalSteps;
}

test("Eval Steps 1 evaluates once, at the end of the run", () => {
  for (const maxSteps of [1, 4, 60, 1000, 123_457, 50_000_000]) {
    assert.equal(
      stepsBetweenEvaluations(evalStepsFromField(1), maxSteps),
      maxSteps,
    );
  }
});

test("the stored value survives the request and shows as 1", () => {
  const stored = JSON.parse(JSON.stringify(evalStepsFromField(1))) as number;
  assert.ok(stored < 1);
  assert.equal(evalStepsForField(stored), 1);
});

test("other values stay as they are", () => {
  for (const value of [0, 0.01, 0.1, 0.5, 0.99, 5, 50]) {
    assert.equal(evalStepsFromField(value), value);
    assert.equal(evalStepsForField(value), value);
  }
  // A 1 that did not come from the field, for example from an API run in History, stays 1.
  assert.equal(evalStepsForField(1), 1);
});
