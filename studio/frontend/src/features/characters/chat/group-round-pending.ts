// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export const useGroupRounds = create(() => new Set<string>());

export function setGroupRoundPending(threadId: string, pending: boolean) {
  useGroupRounds.setState((current) => {
    if (current.has(threadId) === pending) return current;
    const next = new Set(current);
    if (pending) next.add(threadId);
    else next.delete(threadId);
    return next;
  }, true);
}

export function groupRoundPending(threadId: string | null | undefined) {
  return Boolean(threadId && useGroupRounds.getState().has(threadId));
}
