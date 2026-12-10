// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Scope = { key: string; threadId: string | null };

/** Keeps the preview key stable when the open chat gains a saved thread ID after its first message. */
export function editorPreviewScope(
  previous: Scope | null,
  draft: string | undefined,
  threadId: string | null,
  explicitThread: boolean,
): Scope {
  if (draft) return { key: `draft:${draft}`, threadId };
  if (threadId && threadId === previous?.threadId) return previous;
  if (!explicitThread && previous?.threadId === null && previous.key.startsWith("implicit:")) {
    return { key: previous.key, threadId };
  }
  return { key: threadId ? `thread:${threadId}` : `implicit:${previous?.threadId ?? ""}`, threadId };
}
