// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ApiMonitorEntry } from "@/features/chat";

export interface ReplyView {
  reply: string;
  truncated: boolean;
}

/** A mid-stream row preview loses scroll. */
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
