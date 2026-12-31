// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A reply that is only "4417." is an answer, but Markdown reads it as a list with one empty item. */
export function keepLoneNumber(text: string): string {
  return /^\s*\d{1,9}[.)]\s*$/.test(text) ? text.replace(/[.)](?=\s*$)/, "\\$&") : text;
}
