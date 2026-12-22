// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ConversationGroup =
  | "today"
  | "yesterday"
  | "week"
  | "month"
  | "older";

export function conversationGroup(
  createdAt: number,
  now = new Date(),
): ConversationGroup {
  const since = (days: number) =>
    createdAt >=
    new Date(now.getFullYear(), now.getMonth(), now.getDate() - days).getTime();
  if (since(0)) return "today";
  if (since(1)) return "yesterday";
  if (since(7)) return "week";
  return since(30) ? "month" : "older";
}
