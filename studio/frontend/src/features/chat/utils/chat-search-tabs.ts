// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { searchTerms } from "../../../lib/search-match.ts";

export const CHAT_SEARCH_TABS = [
  "all",
  "chats",
  "projects",
  "files",
  "models",
] as const;
export type ChatSearchTab = (typeof CHAT_SEARCH_TABS)[number];
export type ChatSearchKind = Exclude<ChatSearchTab, "all">;
export const CHAT_SEARCH_KINDS = CHAT_SEARCH_TABS.filter(
  (tab): tab is ChatSearchKind => tab !== "all",
);

export interface ChatSearchRow {
  key: string;
  kind: ChatSearchKind;
  title: string;
  time: number;
  haystack: string;
}

export const ALL_TAB_GROUP_LIMIT = 5;
export const RECENT_ROW_LIMIT = 5;

// Folded like every haystack here: "cafe" finds "Café".
export function queryTokens(search: string): string[] {
  return searchTerms(search);
}

export function haystackMatches(haystack: string, tokens: string[]): boolean {
  return tokens.every((token) => haystack.includes(token));
}

// Filter here (cmdk shouldFilter=false): every token must be a substring. Chats matched in the
// user's own messages come first; chats matched only in replies or tool output follow, never hidden.
export function selectVisibleChats<
  T extends { userSearchText: string; searchText: string },
>(items: T[], search: string): [userHits: T[], replyHits: T[]] {
  const tokens = queryTokens(search);
  if (tokens.length === 0) {
    return [items, []];
  }
  const userHits: T[] = [];
  const replyHits: T[] = [];
  for (const it of items) {
    if (haystackMatches(it.userSearchText, tokens)) {
      userHits.push(it);
    } else if (haystackMatches(it.searchText, tokens)) {
      replyHits.push(it);
    }
  }
  return [userHits, replyHits];
}

export function filterRows<T extends ChatSearchRow>(rows: T[], search: string): T[] {
  const tokens = queryTokens(search);
  if (tokens.length === 0) return rows;
  return rows.filter((row) => haystackMatches(row.haystack, tokens));
}

export function stepTab(tab: ChatSearchTab, step: -1 | 1): ChatSearchTab {
  const index = CHAT_SEARCH_TABS.indexOf(tab) + step;
  return CHAT_SEARCH_TABS[Math.min(Math.max(index, 0), CHAT_SEARCH_TABS.length - 1)];
}

export function recentRows<T extends ChatSearchRow>(
  byKind: Record<ChatSearchKind, T[]>,
  limit = RECENT_ROW_LIMIT,
): T[] {
  // Kinds need not arrive sorted by `time`.
  return Object.values(byKind)
    .flat()
    .sort((a, b) => b.time - a.time)
    .slice(0, limit);
}

/** Arrows switch tabs only at the ends of the query, so they still move the caret. */
export function tabStepForKey(
  key: string,
  input: { value: string; selectionStart: number | null; selectionEnd: number | null },
): -1 | 1 | null {
  const { value, selectionStart, selectionEnd } = input;
  if (selectionStart !== selectionEnd) return null;
  if (key === "ArrowLeft" && selectionStart === 0) return -1;
  if (key === "ArrowRight" && selectionEnd === value.length) return 1;
  return null;
}
