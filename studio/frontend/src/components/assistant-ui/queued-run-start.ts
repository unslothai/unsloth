// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const starting = new Set<string>();

interface LastMessage {
  readonly status?: { readonly type: string; readonly reason?: string };
}

/**
 * Call right before the queue sends a prompt that waited behind a reply: its run start must not pull
 * a reader who scrolled up to the bottom. Steering cancels that reply first, and does pull.
 */
export function markQueuedRunStart(
  threadId: string,
  last: LastMessage | undefined,
): void {
  if (last?.status?.reason === "cancelled") return;
  starting.add(threadId);
  // The append emits run start before this timer.
  setTimeout(() => starting.delete(threadId), 0);
}

export function isQueuedRunStart(threadId: string): boolean {
  return starting.has(threadId);
}
