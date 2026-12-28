// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export const useGroupRounds = create(() => new Map<string, symbol>());

const rounds = new Map<string, { views: number; advanced?: string }>();

export function watchGroupRound(threadId: string | null) {
  if (!threadId) return;
  const round = rounds.get(threadId) ?? { views: 0 };
  round.views++;
  rounds.set(threadId, round);
  return () => {
    if (!--round.views) rounds.delete(threadId);
  };
}

export function claimGroupRound(threadId: string, replyId: string) {
  const round = rounds.get(threadId);
  if (!round || round.advanced === replyId) return null;
  const current = useGroupRounds.getState();
  if (current.has(threadId)) return null;
  const owner = Symbol();
  useGroupRounds.setState(new Map(current).set(threadId, owner), true);
  return (advanced = false) => {
    const pending = useGroupRounds.getState();
    if (pending.get(threadId) !== owner) return;
    if (advanced) round.advanced = replyId;
    const next = new Map(pending);
    next.delete(threadId);
    useGroupRounds.setState(next, true);
  };
}

export function groupRoundPending(threadId: string | null | undefined) {
  return Boolean(threadId && useGroupRounds.getState().has(threadId));
}
