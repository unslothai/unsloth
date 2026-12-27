// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const stopped = new Map<string, () => unknown>();

export function offerStoppedReply(
  threadId: string,
  goOn: () => unknown,
): () => void {
  stopped.set(threadId, goOn);
  return () => {
    if (stopped.get(threadId) === goOn) stopped.delete(threadId);
  };
}

/** Without a thread, goes on only if exactly one chat is stopped. */
export function continueStoppedReply(threadId?: string): boolean {
  const [only] = stopped.size === 1 ? stopped.values() : [];
  const goOn = threadId === undefined ? only : stopped.get(threadId);
  goOn?.();
  return goOn !== undefined;
}
