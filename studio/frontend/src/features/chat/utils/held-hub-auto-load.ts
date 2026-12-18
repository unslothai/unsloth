// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A quant picked in Chat that downloads first and loads when the download finishes. */
export interface HubAutoLoadChat {
  contextKey: string;
  // The saved chat the pick was made in; null for a chat with no thread yet.
  threadId: string | null;
}

/** A hidden Chat holds the load for later; a visible one loads only in the chat that picked it. */
export function hubAutoLoadOnComplete(
  pending: HubAutoLoadChat,
  shown: { active: boolean; contextKey: string },
): "hold" | "load" | "drop" {
  if (!shown.active) {
    return "hold";
  }
  return pending.contextKey === shown.contextKey ? "load" : "drop";
}

/** By thread, not context key: a project chat can come back without its project in the key. The runtime
 *  thread lags the route on the way back (and is kept while a reply runs), so both must name the chat. */
export function backInHubAutoLoadChat(
  held: HubAutoLoadChat,
  shown: {
    active: boolean;
    contextKey: string;
    threadId: string | null;
    runtimeThreadId: string | null;
  },
): boolean {
  if (!shown.active) {
    return false;
  }
  if (!held.threadId) {
    return held.contextKey === shown.contextKey;
  }
  return (
    shown.threadId === held.threadId && shown.runtimeThreadId === held.threadId
  );
}
