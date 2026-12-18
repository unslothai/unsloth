// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Which chat a Hub auto-load belongs to. Saved chats are named by thread and drafts by their route,
 *  because a draft's runtime thread is discarded when Chat is left and a new one made on return. */
export interface HubAutoLoadChat {
  /** `thread:<id>` for a saved chat, the draft's route key otherwise; null where Chat names no chat. */
  chatId: string | null;
  /** Set for a saved chat: the runtime must have switched to it too. */
  threadId: string | null;
}

export function shownHubAutoLoadChat(
  view:
    | {
        mode: "single";
        threadId?: string | null;
        newThreadNonce?: string | null;
      }
    | { mode: "project"; projectId: string }
    | { mode: "compare" },
  drafts: { implicitKey: string | null; projectNonce: string },
): HubAutoLoadChat {
  if (view.mode === "single") {
    if (view.threadId) {
      return { chatId: `thread:${view.threadId}`, threadId: view.threadId };
    }
    return {
      chatId: view.newThreadNonce
        ? `new:${view.newThreadNonce}`
        : drafts.implicitKey,
      threadId: null,
    };
  }
  if (view.mode === "project") {
    return {
      chatId: `project:${view.projectId}:${drafts.projectNonce}`,
      threadId: null,
    };
  }
  return { chatId: null, threadId: null };
}

/** A draft saved after the pick is routed to its thread; the pick follows it there. */
export function rekeyedHubAutoLoadChat(
  pick: HubAutoLoadChat,
  savedDrafts: ReadonlyMap<string, HubAutoLoadChat>,
): HubAutoLoadChat {
  return (pick.chatId && savedDrafts.get(pick.chatId)) || pick;
}

/** Both completion paths load only here. The route names the chat at once; the runtime thread lags it on the
 *  way back and is kept while a reply runs, so a saved chat needs both. */
export function inHubAutoLoadChat(
  pick: HubAutoLoadChat & { contextKey: string },
  shown: HubAutoLoadChat & {
    active: boolean;
    contextKey: string;
    runtimeThreadId: string | null;
  },
): boolean {
  if (!shown.active) {
    return false;
  }
  if (pick.chatId === null) {
    return pick.contextKey === shown.contextKey;
  }
  if (pick.chatId !== shown.chatId) {
    return false;
  }
  return pick.threadId === null || shown.runtimeThreadId === pick.threadId;
}
