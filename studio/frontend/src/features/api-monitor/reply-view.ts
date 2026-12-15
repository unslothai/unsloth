// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// React-free so the node --test suite can import it.

import type { ApiMonitorEntry } from "@/features/chat";

export interface ReplyView {
  reply: string;
  truncated: boolean;
}

/** Prefers a detail only once it is as fresh as the row, or the panel rewinds. A streamed
 * reply keeps its last detail until the next lands: falling back to the 360-char row preview
 * shrank the box every poll and lost the reader's scroll position. */
export function replyView(
  entry: ApiMonitorEntry,
  detail: ApiMonitorEntry | undefined,
): ReplyView {
  if (detail == null) {
    return { reply: entry.reply_preview, truncated: entry.reply_truncated };
  }
  if (detail.status === entry.status && detail.updated_at >= entry.updated_at) {
    return { reply: detail.reply ?? entry.reply_preview, truncated: false };
  }
  if (
    detail.status === "running" &&
    detail.reply != null &&
    detail.reply.length >= entry.reply_preview.length
  ) {
    return { reply: detail.reply, truncated: false };
  }
  return { reply: entry.reply_preview, truncated: entry.reply_truncated };
}
