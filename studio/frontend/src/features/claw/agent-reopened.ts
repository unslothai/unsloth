// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const EVENT = "unsloth:agent-reopened";

/** Agent was clicked in the sidebar while its page was already open. */
export function reopenAgent(): void {
  window.dispatchEvent(new Event(EVENT));
}

export function onAgentReopened(listener: () => void): () => void {
  window.addEventListener(EVENT, listener);
  return () => window.removeEventListener(EVENT, listener);
}
