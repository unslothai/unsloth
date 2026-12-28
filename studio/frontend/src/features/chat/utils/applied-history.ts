// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ChatHistoryRevision } from "../api/chat-api";
import type { MessageRecord } from "../types";
import { generationNeedsRecovery } from "./chat-generation-recovery";

type HistoryRead = {
  messages: readonly Pick<MessageRecord, "metadata">[];
  revision?: number;
};

export type AppliedHistory = {
  /** Call only with a read the view now shows. */
  record: (threadId: string, read: HistoryRead) => void;
  /** True when reading the thread again would return the rows already shown. */
  isCurrent: (threadId: string) => Promise<boolean>;
};

/** Remembers which saved revision a chat view shows, so a wake need not re-read a long chat. */
export function createAppliedHistory(
  fetchRevision: (
    threadIds: readonly string[],
  ) => Promise<ChatHistoryRevision | null>,
): AppliedHistory {
  let applied: { threadId: string; revision: number } | null = null;
  return {
    record(threadId, { messages, revision }) {
      // An unfinished reply needs its rows again to resume, even when they have not changed.
      const unfinished = messages.some(({ metadata }) =>
        generationNeedsRecovery((metadata ?? {}) as Record<string, unknown>),
      );
      applied =
        revision === undefined || unfinished ? null : { threadId, revision };
    },
    async isCurrent(threadId) {
      const known = applied;
      if (known?.threadId !== threadId) return false;
      const now = await fetchRevision([threadId]).catch(() => null);
      return applied === known && now?.threads[threadId] === known.revision;
    },
  };
}
