// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Replies that only this page can go on reading (a turn with a photo), by run. */
const live = new Map<string, () => void>();

export function trackPageBoundReply(runId: string, stop: () => void): void {
  live.set(runId, stop);
}

export function forgetPageBoundReply(runId: string): void {
  live.delete(runId);
}

/** A closed page takes its Allow and Deny along: stop what waits for them, or it holds the model. */
export function stopRepliesWaitingOnThisPage(
  confirmations: Readonly<Record<string, { runId?: string }>>,
): void {
  const waiting = new Set(Object.values(confirmations).map(({ runId }) => runId));
  for (const [runId, stop] of live) {
    if (waiting.has(runId)) stop();
  }
}
