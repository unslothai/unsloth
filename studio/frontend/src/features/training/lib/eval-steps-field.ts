// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The Eval Steps field is a fraction of the run. Trainers read a value below 1 that way, but read 1
// as "every step", so a 1 typed in the field is stored as the largest number below 1: one
// evaluation, at the end. Values from the API, a recipe or History keep their own meaning.
const WHOLE_RUN = 1 - Number.EPSILON / 2;

export function evalStepsFromField(value: number): number {
  return value === 1 ? WHOLE_RUN : value;
}

export function evalStepsForField(evalSteps: number): number {
  return evalSteps === WHOLE_RUN ? 1 : evalSteps;
}
