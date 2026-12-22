// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { clawDay } from "../time-zone.ts";
import type { ClawConversation, ClawJobDay } from "../types";

export type TimelineKind = "all" | "chats" | "jobs";

export type TimelineItem =
  | { key: string; at: number; chat: ClawConversation }
  | { key: string; at: number; jobDay: ClawJobDay };

export interface TimelineDay {
  key: string;
  near: "today" | "yesterday" | null;
  label: string;
  items: TimelineItem[];
}

/** Chats and job results in one list, newest first, headed by day in the agent's zone. */
export function buildTimeline({
  chats,
  current,
  jobDays,
  moreChats,
  kind,
  zone,
  locale,
  now = Date.now(),
}: {
  chats: ClawConversation[];
  current: string | null;
  jobDays: ClawJobDay[];
  /** Older chats are still to load. */
  moreChats: boolean;
  kind: TimelineKind;
  zone?: string;
  locale?: string;
  now?: number;
}): TimelineDay[] {
  const items: TimelineItem[] = [];
  if (kind !== "jobs") {
    for (const chat of chats) {
      const at = chat.thread_id === current ? Math.max(chat.created_at, chat.updated_at ?? 0) : chat.created_at;
      items.push({ key: chat.thread_id, at, chat });
    }
  }
  if (kind !== "chats") {
    // Results older than the last chat loaded wait for it, or the next page would land above them.
    const from = kind === "all" && moreChats ? (chats.at(-1)?.created_at ?? 0) : 0;
    for (const jobDay of jobDays) {
      if (jobDay.at >= from) items.push({ key: `${jobDay.slug}-${jobDay.at}`, at: jobDay.at, jobDay });
    }
  }
  items.sort((a, b) => b.at - a.at);
  const days: TimelineDay[] = [];
  for (const item of items) {
    const { key, near, label } = clawDay(item.at, zone, locale, now);
    const last = days.at(-1);
    if (last?.key === key) last.items.push(item);
    else days.push({ key, near, label, items: [item] });
  }
  return days;
}
