// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Asks the open chat to check for writes now instead of at its next poll: something outside the
 * chat (the claw's event stream) says one just landed. Chat's remote-history watch listens. */
export const CHAT_HISTORY_POLL_EVENT = "unsloth:chat-history-poll";

export function requestChatHistoryPoll(): void {
  window.dispatchEvent(new Event(CHAT_HISTORY_POLL_EVENT));
}
