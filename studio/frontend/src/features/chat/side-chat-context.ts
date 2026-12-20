// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type ContextMessage = { role: "user" | "assistant"; content: string };

// By side chat thread id (local and, once sent, remote): the main chat's turns to send ahead of its own.
const contexts = new Map<string, () => ContextMessage[]>();

export function registerSideChatContext(
  threadIds: readonly string[],
  read: () => ContextMessage[],
): () => void {
  for (const id of threadIds) contexts.set(id, read);
  return () => {
    for (const id of threadIds)
      if (contexts.get(id) === read) contexts.delete(id);
  };
}

/** The main chat so far, read as the side chat sends, so it never shows in the side chat itself. */
export function sideChatContext(
  threadId: string | null | undefined,
): ContextMessage[] {
  return (threadId && contexts.get(threadId)?.()) || [];
}
