// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A Read aloud press inside a reply with text selected reads only that text, on every engine.

const FRESH_MS = 2000;
let pending: { text: string; at: number } | null = null;

/** The selection's text when it lies inside `root`, else null. */
export function selectedTextWithin(root: Element | null, selection: Selection | null): string | null {
  if (!root || !selection || selection.isCollapsed || selection.rangeCount === 0) return null;
  const range = selection.getRangeAt(0);
  if (!root.contains(range.startContainer) || !root.contains(range.endContainer)) return null;
  const text = selection.toString().trim();
  return text || null;
}

/** Called by the Read aloud button just before it speaks; null keeps the whole reply. */
export function readSelectionNext(text: string | null, now = Date.now()): void {
  pending = text ? { text, at: now } : null;
}

/** The adapter takes it once; stale or unused selections never leak into a later read. */
export function takeReadSelection(now = Date.now()): string | null {
  const next = pending;
  pending = null;
  return next && now - next.at <= FRESH_MS ? next.text : null;
}
