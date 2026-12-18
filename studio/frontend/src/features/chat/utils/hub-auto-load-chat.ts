// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ChatSearch } from "../chat-search";

/** The chat the user navigated to. Unlike the runtime's open thread, it holds while Chat is hidden and is
 *  current on the first render back. */
export function chatRouteKey(search: ChatSearch): string {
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
    return `project:${search.project}`;
  }
  return "chat";
}

/** A Hub auto-load runs only in the chat it was picked in: the same route, or the saved thread a draft is
 *  routed to on its first save (the thread the pick is stored on). Another chat abandons it. */
export function inHubAutoLoadChat(
  pick: { route: string; threadId: string | null },
  route: string,
): boolean {
  return (
    route === pick.route ||
    (pick.threadId !== null && route === `thread:${pick.threadId}`)
  );
}
