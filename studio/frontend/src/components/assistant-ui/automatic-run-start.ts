// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const starting = new Set<string>();

/** For runs the reader did not start: they must not scroll a reader who scrolled up. */
export function markAutomaticRunStart(threadId: string): void {
  starting.add(threadId);
  setTimeout(() => starting.delete(threadId), 0);
}

export function isAutomaticRunStart(threadId: string): boolean {
  return starting.has(threadId);
}
