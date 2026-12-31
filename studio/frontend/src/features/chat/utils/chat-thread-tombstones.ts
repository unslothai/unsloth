// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Reads accept legacy plain strings and {id, deletedAt}. */

interface Tombstone {
  id: string;
  deletedAt: number;
  pending?: boolean;
}

const TOMBSTONES_KEY = "unsloth_chat_deleted_thread_ids";
const TOMBSTONE_MAX_AGE_MS = 90 * 24 * 60 * 60 * 1000;
const TOMBSTONE_MAX_COUNT = 5000;
const DELETE_REQUEST_MAX_MS = 2 * 60 * 1000;

const deletedThreads = new Map<string, Tombstone>();

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

function nowMs(): number {
  return Date.now();
}

function isTombstone(value: unknown): value is Tombstone {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as Tombstone).id === "string" &&
    typeof (value as Tombstone).deletedAt === "number"
  );
}

function loadTombstones(): Tombstone[] {
  if (!canUseStorage()) return [];
  try {
    const raw = JSON.parse(localStorage.getItem(TOMBSTONES_KEY) ?? "[]");
    if (!Array.isArray(raw)) return [];
    const now = nowMs();
    const out: Tombstone[] = [];
    for (const item of raw) {
      if (typeof item === "string") {
        out.push({ id: item, deletedAt: now });
      } else if (isTombstone(item)) {
        out.push(item);
      }
    }
    return out;
  } catch {
    return [];
  }
}

function gc(): void {
  const cutoff = nowMs() - TOMBSTONE_MAX_AGE_MS;
  for (const [id, t] of deletedThreads) {
    if (t.deletedAt < cutoff) deletedThreads.delete(id);
  }
  if (deletedThreads.size > TOMBSTONE_MAX_COUNT) {
    const sorted = Array.from(deletedThreads.entries()).sort(
      (a, b) => a[1].deletedAt - b[1].deletedAt,
    );
    const drop = sorted.slice(0, deletedThreads.size - TOMBSTONE_MAX_COUNT);
    for (const [id] of drop) deletedThreads.delete(id);
  }
}

function persist(): void {
  if (!canUseStorage()) return;
  try {
    const arr = Array.from(deletedThreads.values());
    localStorage.setItem(TOMBSTONES_KEY, JSON.stringify(arr));
  } catch {
    // ignore quota errors
  }
}

for (const t of loadTombstones()) {
  deletedThreads.set(t.id, t);
}
gc();

const deletedListeners = new Set<(threadIds: string[], pairIds: string[]) => void>();

export function markChatThreadDeleted(threadId: string): void {
  deletedThreads.set(threadId, { id: threadId, deletedAt: nowMs(), pending: true });
  gc();
  persist();
  for (const listener of deletedListeners) listener([threadId], []);
}

export function onChatThreadsDeleted(listener: (threadIds: string[], pairIds: string[]) => void): () => void {
  deletedListeners.add(listener);
  return () => deletedListeners.delete(listener);
}

/** `quiet` skips listeners, for deletes that can still fail and roll back. */
export function markChatThreadsDeleted(threadIds: Iterable<string>, { quiet = false } = {}): void {
  const now = nowMs();
  const ids = [...threadIds];
  for (const id of ids) {
    deletedThreads.set(id, { id, deletedAt: now, pending: quiet || undefined });
  }
  gc();
  persist();
  if (!quiet) notifyChatThreadsDeleted(ids, []);
}

export function notifyChatThreadsDeleted(threadIds: string[], pairIds: string[]): void {
  for (const listener of deletedListeners) listener(threadIds, pairIds);
}

export function isChatThreadDeleted(threadId: string, askedAt = 0): boolean {
  const tombstone = deletedThreads.get(threadId);
  if (!tombstone) return false;
  return tombstone.deletedAt + (tombstone.pending ? DELETE_REQUEST_MAX_MS : 0) >= askedAt;
}

// Servers never list deleted chats.
export function noteThreadsListed(threadIds: string[], askedAt: number): void {
  removeChatThreadTombstones(threadIds.filter((id) => !isChatThreadDeleted(id, askedAt)));
}

export function removeChatThreadTombstones(threadIds: Iterable<string>): void {
  let changed = false;
  for (const id of threadIds) {
    if (deletedThreads.delete(id)) changed = true;
  }
  if (changed) persist();
}
