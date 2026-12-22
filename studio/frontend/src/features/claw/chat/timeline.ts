// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { clawDay } from "../time-zone.ts";
import type { ClawConversation, ClawJobDay } from "../types";

export type TimelineStatus = "progress" | "attention" | "completed";

export interface TimelineFilter {
  status: TimelineStatus | null;
  hideScheduled: boolean;
}

export interface TimelineLive {
  working: ReadonlySet<string>;
  waiting: ReadonlySet<string>;
}

export type TimelineItem =
  | { key: string; at: number; chat: ClawConversation }
  | { key: string; at: number; jobDay: ClawJobDay };

export interface TimelineDay {
  key: string;
  near: "today" | "yesterday" | null;
  label: string;
  items: TimelineItem[];
}

export function chatStatus(chat: ClawConversation, { working, waiting }: TimelineLive): TimelineStatus | null {
  if (waiting.has(chat.thread_id)) return "attention";
  if (working.has(chat.thread_id)) return "progress";
  return chat.titled || chat.opening ? "completed" : null;
}

/** `latest`: no later day of the same job, as a failure that has since been put right needs nobody. */
export function jobDayStatus({ last }: ClawJobDay, latest: boolean, { waiting }: TimelineLive): TimelineStatus | null {
  if (last.thread_id && waiting.has(last.thread_id)) return "attention";
  if (last.status === "queued" || last.status === "running") return "progress";
  if (last.status === "failed") return latest ? "attention" : null;
  return "completed";
}

export function buildTimeline({
  chats,
  current,
  jobDays,
  moreChats,
  filter,
  live,
  zone,
  locale,
  now = Date.now(),
}: {
  chats: ClawConversation[];
  current: string | null;
  jobDays: ClawJobDay[];
  moreChats: boolean;
  filter: TimelineFilter;
  live: TimelineLive;
  zone?: string;
  locale?: string;
  now?: number;
}): TimelineDay[] {
  const items: TimelineItem[] = [];
  const { status } = filter;
  for (const chat of chats) {
    if (status && chatStatus(chat, live) !== status) continue;
    const at = chat.thread_id === current ? Math.max(chat.created_at, chat.updated_at ?? 0) : chat.created_at;
    items.push({ key: chat.thread_id, at, chat });
  }
  if (!filter.hideScheduled) {
    const newest = new Map<string, number>();
    for (const { slug, at } of jobDays) newest.set(slug, Math.max(at, newest.get(slug) ?? 0));
    // Results older than the last chat loaded wait for it, or the next page would land above them.
    const from = moreChats ? (chats.at(-1)?.created_at ?? 0) : 0;
    for (const jobDay of jobDays) {
      if (jobDay.at < from) continue;
      if (status && jobDayStatus(jobDay, newest.get(jobDay.slug) === jobDay.at, live) !== status) continue;
      items.push({ key: `${jobDay.slug}-${jobDay.at}`, at: jobDay.at, jobDay });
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
