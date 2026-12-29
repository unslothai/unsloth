// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ChatHistoryRevision } from "../api/chat-api";
import type { MessageRecord } from "../types";
import { generationNeedsRecovery, isLiveGenerationRun } from "./chat-generation-recovery";

type HistoryRead = {
  messages: readonly Pick<MessageRecord, "metadata">[];
  revision?: number;
  source?: string;
};

type View = readonly { message: object }[];

export function createAppliedHistory(
  fetchRevision: (
    threadIds: readonly string[],
  ) => Promise<ChatHistoryRevision | null>,
  getView: () => View,
) {
  let applied: {
    threadId: string;
    revision: number;
    source: string;
    count: number;
    shown: WeakSet<object>;
  } | null = null;
  return {
    record(threadId: string, { messages, revision, source }: HistoryRead, view = getView()) {
      applied = null;
      if (!source || revision === undefined || messages.length !== view.length) return;
      for (const { metadata } of messages) {
        const id = metadata?.generationRunId;
        if (generationNeedsRecovery(metadata ?? {}) || (typeof id === "string" && isLiveGenerationRun(id))) return;
      }
      // A rollback can replace the view without a server write.
      const shown = new WeakSet(view.map(({ message }) => message));
      applied = { threadId, revision, source, count: view.length, shown };
    },
    async isCurrent(threadId: string) {
      const known = applied;
      if (known?.threadId !== threadId) return false;
      const now = await fetchRevision([threadId]).catch(() => null);
      if (applied !== known || now?.source !== known.source || now.threads?.[threadId] !== known.revision) return false;
      const view = getView();
      return view.length === known.count && view.every(({ message }) => known.shown.has(message));
    },
  };
}
