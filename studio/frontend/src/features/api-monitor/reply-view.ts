// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// React-free so the node --test suite can import it.

import type { ApiMonitorEntry } from "@/features/chat";

export interface ReplyView {
  reply: string;
  truncated: boolean;
}

/** Uses the detail once it has the row's status and is as fresh, or while running and not shorter than the preview; falling back to the row preview mid-stream shrinks the box and loses scroll position. */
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
