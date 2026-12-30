// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The form of a Generate that waits until its model has loaded. */
export interface WaitingForm<T> {
  atPress: T;
  /** The form as it last was while the model loaded. */
  meanwhile: T;
}

/**
 * What the waiting Generate draws: what was in the form at the press, also where the person went on to the
 * next picture meanwhile. A field that only the page changed, when the model was ready (its steps, a size
 * cut to its limits), keeps the page's value.
 */
export function submittedForm<T extends object>(waiting: WaitingForm<T>, now: T): T {
  const form = { ...now };
  for (const key of Object.keys(waiting.atPress) as (keyof T)[]) {
    if (!Object.is(waiting.meanwhile[key], waiting.atPress[key])) form[key] = waiting.atPress[key];
  }
  return form;
}
