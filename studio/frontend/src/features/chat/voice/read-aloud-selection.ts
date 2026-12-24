// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const FRESH_MS = 2000;
let pending: { text: string; at: number } | null = null;

/** The selection toolbar's Read aloud: the next read speaks this text instead of the whole reply. */
export function readSelectionNext(text: string, now = Date.now()): void {
  pending = text ? { text, at: now } : null;
}

/** Taken once; a stale one never leaks into a later or automatic read. */
export function takeReadSelection(now = Date.now()): string | null {
  const next = pending;
  pending = null;
  return next && now - next.at <= FRESH_MS ? next.text : null;
}
