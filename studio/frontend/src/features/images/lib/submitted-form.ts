// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface WaitingForm<T> {
  atPress: T;
  meanwhile: T;
}

/** The form at the press, except fields only the page changed when the model was ready (its steps, a size cut to its limits). */
export function submittedForm<T extends object>(waiting: WaitingForm<T>, now: T): T {
  const form = { ...now };
  for (const key of Object.keys(waiting.atPress) as (keyof T)[]) {
    if (!Object.is(waiting.meanwhile[key], waiting.atPress[key])) form[key] = waiting.atPress[key];
  }
  return form;
}

export function withModelDefaults<T extends { steps: number; guidance: number }>(
  form: T,
  untouched: { steps: number; guidance: number },
  model: { steps: number; guidance: number },
): T {
  return {
    ...form,
    steps: form.steps === untouched.steps ? model.steps : form.steps,
    guidance: form.guidance === untouched.guidance ? model.guidance : form.guidance,
  };
}
