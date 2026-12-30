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

export function queryTokens(search: string): string[] {
  return searchTerms(search);
}

export function haystackMatches(haystack: string, tokens: string[]): boolean {
  return tokens.every((token) => haystack.includes(token));
}

export function serverTerms(search: string): string[] {
  return [...new Set(queryTokens(search))];
}

export interface UnloadedChatMatches {
  terms: string[];
  byTerm: { user: ReadonlySet<string>; other: ReadonlySet<string> }[];
}

export function answersSearch(
  { terms }: UnloadedChatMatches,
  search: string,
): boolean {
  return terms.join(" ") === serverTerms(search).join(" ");
}

/** Stands in for the answer while a word is typed on or deleted. */
export function nearlyAnswersSearch(
  { terms }: UnloadedChatMatches,
  search: string,
): boolean {
  const answered = terms.join(" ");
  const asked = serverTerms(search).join(" ");
  return asked.startsWith(answered) || answered.startsWith(asked);
}

export interface SearchableChat {
  userSearchText: string;
  searchText: string;
  unloadedThreadIds?: string[];
}

export function selectVisibleChats<T extends SearchableChat>(
  items: T[],
  search: string,
  unloaded?: UnloadedChatMatches,
): [userHits: T[], replyHits: T[]] {
  const tokens = queryTokens(search);
  if (tokens.length === 0) {
    return [items, []];
  }
  const serverMatches = (ids: string[], text: string, userOnly: boolean) =>
    unloaded !== undefined &&
    unloaded.byTerm.length > 0 &&
    unloaded.byTerm.every(
      ({ user, other }, i) =>
        text.includes(unloaded.terms[i]) ||
        ids.some((id) => user.has(id) || (!userOnly && other.has(id))),
    );
  const matches = (it: T, text: string, userOnly: boolean) =>
    haystackMatches(text, tokens) ||
    (it.unloadedThreadIds !== undefined &&
      serverMatches(it.unloadedThreadIds, text, userOnly));
  const userHits: T[] = [];
  const replyHits: T[] = [];
  for (const it of items) {
    if (matches(it, it.userSearchText, true)) {
      userHits.push(it);
    } else if (matches(it, it.searchText, false)) {
      replyHits.push(it);
    }
  }
  return [userHits, replyHits];
}

/** Once every answered word is typed on, only the chats that matched them all can still match. */
export function chatsLeftToSearch<T extends SearchableChat>(
  chats: T[],
  search: string,
  answered: UnloadedChatMatches,
): T[] {
  const asked = serverTerms(search);
  // Saved tool results can escape these three twice, so the server may miss a chat until another word is typed.
  const narrows = (word: string) =>
    !/["\\/]/.test(word) && asked.some((term) => term.includes(word));
  return answered.terms.length > 0 && answered.terms.every(narrows)
    ? selectVisibleChats(chats, answered.terms.join(" "), answered).flat()
    : chats;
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
