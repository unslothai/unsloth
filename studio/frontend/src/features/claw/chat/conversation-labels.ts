// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { fallbackTitleFromUserText } from "@/features/chat";
import type { useT } from "@/i18n";
import { withTimeFormat } from "@/lib/time-format";
import type { ClawConversation } from "../types";
import { conversationGroup } from "./conversation-groups";

export function conversationWhen(
  createdAt: number,
  t: ReturnType<typeof useT>,
  now = new Date(),
): string {
  const date = new Date(createdAt);
  const time = date.toLocaleTimeString([], withTimeFormat({ hour: "numeric", minute: "2-digit" }));
  const day = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const started = new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
  return started === day
    ? t("claw.conversations.today", { time })
    : day - started === 24 * 3600 * 1000
      ? t("claw.conversations.yesterday", { time })
      : date.toLocaleString([], withTimeFormat({
          month: "short",
          day: "numeric",
          year: date.getFullYear() === now.getFullYear() ? undefined : "numeric",
          hour: "numeric",
          minute: "2-digit",
        }));
}

export function conversationTitle(item: ClawConversation): string | null {
  if (item.titled) return item.title;
  return item.opening ? fallbackTitleFromUserText(item.opening) : null;
}

/** What tells two rows of one group apart: the time within a day, else the date. */
export function conversationStamp(createdAt: number, now = new Date()): string {
  const date = new Date(createdAt);
  const group = conversationGroup(createdAt, now);
  return group === "today" || group === "yesterday"
    ? date.toLocaleTimeString([], withTimeFormat({ hour: "numeric", minute: "2-digit" }))
    : date.toLocaleDateString([], {
        month: "short",
        day: "numeric",
        year: date.getFullYear() === now.getFullYear() ? undefined : "numeric",
      });
}
