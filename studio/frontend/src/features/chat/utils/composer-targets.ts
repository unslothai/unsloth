// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** What each composer on screen offers, by thread: a side chat's is open beside the main one. */
export function composerTargets<T extends object>() {
  const targets = new Map<string, T>();
  return {
    get: (threadId: string): T | undefined => targets.get(threadId),
    set(threadId: string, target: T): () => void {
      targets.set(threadId, target);
      return () => {
        if (targets.get(threadId) === target) targets.delete(threadId);
      };
    },
  };
}
