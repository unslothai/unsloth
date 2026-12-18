// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ChatSearch } from "../chat-search";

/** Names the chat on screen for a Hub auto-load. It comes from the route, which holds while Chat is hidden, not
 *  the runtime's open thread, which is cleared then. A draft has its own key, never shared with a later draft. */
export function hubAutoLoadChatKey(
  search: ChatSearch,
  drafts: { implicitKey: string | null; projectNonce: string },
): string {
  if (search.thread) {
    return `thread:${search.thread}`;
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

/** A draft's first save routes it to `?thread=<its thread>`. A pick made in the draft moves with it, and the
 *  draft's key is retired. */
export function followDraftSave(
  pickKey: string | null,
  previous: { key: string; threadId: string | null } | null,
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
