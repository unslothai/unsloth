// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ClawSearch } from "./claw-search";
import { openApprovals } from "./events";
import { useClawStore } from "./store";

const EVENT = "unsloth:agent-reopened";

export function leaveAgent(search: ClawSearch): void {
  useClawStore.setState({ leftChat: search.conversation ?? null });
}

/** Back to the chat that was open, unless the current one has something new. */
export function returnToAgent(): ClawSearch {
  const { status, unseen, leftChat } = useClawStore.getState();
  if (!leftChat || unseen > 0 || openApprovals(status).length) return {};
  return { conversation: leftChat };
}

export function reopenAgent(): void {
  window.dispatchEvent(new Event(EVENT));
}

export function onAgentReopened(listener: () => void): () => void {
  window.addEventListener(EVENT, listener);
  return () => window.removeEventListener(EVENT, listener);
}
