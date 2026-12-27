// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ChatSearch } from "../chat-search";
import { normalizeModelRef } from "../lib/training-compare-handoff.ts";

export function hubAutoLoadChatKey(
  search: ChatSearch,
  drafts: { implicitKey: string | null; projectNonce: string; focusedSplitId?: string },
): string {
  const thread = drafts.focusedSplitId ?? search.thread;
  if (thread) {
    return `thread:${thread}`;
  }
  if (search.compare) {
    return `compare:${search.compare}`;
  }
  if (search.new) {
    return `new:${search.new}`;
  }
  if (search.project) {
    return `project:${search.project}:${drafts.projectNonce}`;
  }
  return drafts.implicitKey ?? "chat";
}

export function followDraftSave(
  pickKey: string | null,
  previous: ShownDraft | null,
  key: string,
): string | null {
  if (
    pickKey !== null &&
    previous !== null &&
    pickKey === previous.key &&
    previous.threadId !== null &&
    key === `thread:${previous.threadId}`
  ) {
    return key;
  }
  return pickKey;
}

type ShownDraft = { key: string; threadId: string | null };

export function stepShownDraft(
  pickKey: string | null,
  shown: ShownDraft | null,
  now: ShownDraft & { active: boolean },
): { pickKey: string | null; shown: ShownDraft | null } {
  if (!now.active) return { pickKey, shown };
  return {
    pickKey: followDraftSave(pickKey, shown, now.key),
    shown: { key: now.key, threadId: now.threadId },
  };
}

export function hubAutoLoadStillWanted(
  pick: { originCheckpoint: string; originGgufVariant: string | null; intent: number },
  now: { checkpoint: string; ggufVariant: string | null; intent: number },
): boolean {
  return (
    normalizeModelRef(pick.originCheckpoint) === normalizeModelRef(now.checkpoint) &&
    pick.originGgufVariant === now.ggufVariant &&
    pick.intent === now.intent
  );
}

/** Replaying a deleted repo's pick would download it again. */
export function heldPickAfterDelete<T extends { selection: { id: string } }>(
  held: T | null,
  deletedRepoId: string,
): T | null {
  return held && normalizeModelRef(held.selection.id) === normalizeModelRef(deletedRepoId) ? null : held;
}
