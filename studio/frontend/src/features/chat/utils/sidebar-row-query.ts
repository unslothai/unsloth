// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SidebarRowsRequest } from "../api/chat-api";
import { isAsleep } from "./chat-sleep.ts";

export const SIDEBAR_PAGE_SIZE = 20;

export type SidebarRowQuery = Omit<SidebarRowsRequest, "limit" | "cursor">;

export function sidebarRowQuery(
  query: Partial<SidebarRowQuery>,
): SidebarRowQuery {
  return {
    archived: query.archived ?? false,
    sleeping: query.sleeping ?? false,
    projectId: query.projectId ?? null,
    unfiledOnly: query.unfiledOnly ?? false,
    includeIds: query.includeIds ?? null,
    excludeIds: [...new Set(query.excludeIds ?? [])].sort(),
    sort: query.sort ?? "updated",
    manualOrder: query.sort === "manual" ? (query.manualOrder ?? []) : null,
  };
}

export function sidebarRowQueryKey(query: SidebarRowQuery): string {
  return JSON.stringify(query);
}

interface QueryRow {
  id: string;
  projectId?: string | null;
  threadIds?: string[];
  sleepUntil?: number | null;
  sleepEvent?: string | null;
}

export function applySidebarRowQuery<T extends QueryRow>(
  rows: readonly T[],
  query: SidebarRowQuery,
): T[] {
  const include = query.includeIds ? new Set(query.includeIds) : null;
  const exclude = new Set(query.excludeIds);
  const now = Date.now();
  const out = rows.filter((row) => {
    if (include && !include.has(row.id) && !row.threadIds?.some((id) => include.has(id))) {
      return false;
    }
    if (exclude.has(row.id)) return false;
    if (!query.archived && isAsleep(row, now) !== query.sleeping) return false;
    if (
      query.projectId !== null &&
      (row.projectId ?? null) !== query.projectId
    ) {
      return false;
    }
    if (query.unfiledOnly && row.projectId) return false;
    return true;
  });
  if (query.sort !== "manual" || !query.manualOrder?.length) return out;
  const rank = new Map(query.manualOrder.map((id, index) => [id, index]));
  return out.sort((a, b) => (rank.get(a.id) ?? -1) - (rank.get(b.id) ?? -1));
}

/** Whether the query can list a chat that just stored a message, which also ends its sleep. */
export function mayListSavedChat(query: SidebarRowQuery, chat: QueryRow): boolean {
  if (query.sleeping) return false;
  const awake = { ...chat, sleepUntil: null, sleepEvent: null };
  return applySidebarRowQuery([awake], query).length > 0;
}

export function mergeManualOrderTail(
  next: readonly string[],
  full: readonly string[],
): string[] {
  const seen = new Set(next);
  const out = [...next];
  for (const id of full) {
    if (!seen.has(id)) {
      seen.add(id);
      out.push(id);
    }
  }
  return out;
}

/** Rows ranked past the last loaded chat wait for their page while paging. */
export function holdRowsPastLoadedChats<T extends { id: string; kind: string }>(
  rows: readonly T[],
  order: readonly string[] | undefined,
  hasMore: boolean,
): T[] {
  if (!hasMore) return [...rows];
  const rank = new Map((order ?? []).map((id, index) => [id, index]));
  const key = (row: T) => rank.get(row.id) ?? -1;
  const chats = rows.filter((row) => row.kind === "chat");
  const edge = chats.length ? key(chats[chats.length - 1]) : -1;
  return rows.filter(
    (row) =>
      row.kind === "chat" || (key(row) === -1 && row.kind === "project") || key(row) < edge,
  );
}

/** Saved order: dragged rows, unloaded unranked chats, then the rest in place. */
export function settledManualOrder(
  dragged: readonly string[],
  all: readonly string[],
  current: readonly string[],
): string[] {
  const ranked = new Set(current);
  return mergeManualOrderTail(
    mergeManualOrderTail(dragged, all.filter((id) => !ranked.has(id))),
    current,
  );
}
