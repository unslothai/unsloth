// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const starting = new Set<string>();

interface LastMessage {
  readonly status?: { readonly type: string; readonly reason?: string };
}

export function markQueuedRunStart(
  threadId: string,
  last: LastMessage | undefined,
): void {
  // Steering cancels the reply first, and should still scroll down.
  if (last?.status?.reason === "cancelled") return;
  starting.add(threadId);
  setTimeout(() => starting.delete(threadId), 0);
}

export function isQueuedRunStart(threadId: string): boolean {
  return starting.has(threadId);
}
