// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors the backend's order (newest, or the manual key) so a drag lands instantly. */

export const GALLERY_CHANGED_EVENT = "unsloth:gallery-changed";

export type GalleryKind = "images" | "videos" | "audio";

/** Both pages stay mounted and load only on mount, so a restore from Settings needs this. */
export function notifyGalleryChanged(kind: GalleryKind): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(new CustomEvent(GALLERY_CHANGED_EVENT, { detail: { kind } }));
}

/** Calls back when kind changed elsewhere. Returns an unsubscriber. */
export function subscribeGalleryChanged(kind: GalleryKind, onChanged: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const handler = (event: Event) => {
    const detail = (event as CustomEvent<{ kind?: string }>).detail;
    if (detail?.kind === kind) onChanged();
  };
  window.addEventListener(GALLERY_CHANGED_EVENT, handler);
  return () => window.removeEventListener(GALLERY_CHANGED_EVENT, handler);
}

export const ARCHIVE_CHANGED_EVENT = "unsloth:archive-changed";

/** Archived shelf changed; kept apart from the gallery event so a delete skips the refetch. */
export function notifyArchiveChanged(kind: GalleryKind): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(new CustomEvent(ARCHIVE_CHANGED_EVENT, { detail: { kind } }));
}

/** Calls back when the archive of `kind` changed elsewhere. Returns an unsubscriber. */
export function subscribeArchiveChanged(kind: GalleryKind, onChanged: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const handler = (event: Event) => {
    const detail = (event as CustomEvent<{ kind?: string }>).detail;
    if (detail?.kind === kind) onChanged();
  };
  window.addEventListener(ARCHIVE_CHANGED_EVENT, handler);
  return () => window.removeEventListener(ARCHIVE_CHANGED_EVENT, handler);
}

/** The two fields these helpers care about; both gallery record types structurally satisfy it. */
export interface FlaggableItem {
  id: string;
  archived?: boolean;
  /** Epoch seconds (drag key, else file mtime). */
  order_at?: number | null;
  created_at: number | string;
}

/** Images store seconds, videos an ISO string. */
function orderKey(item: FlaggableItem): number {
  return item.order_at ?? creationTime(item);
}

function creationTime(item: FlaggableItem): number {
  return typeof item.created_at === "number"
    ? item.created_at
    : Date.parse(item.created_at) / 1000;
}

function newestFirst<T extends FlaggableItem>(a: T, b: T): number {
  return orderKey(b) - orderKey(a);
}

export function sortGalleryItems<T extends FlaggableItem>(items: T[]): T[] {
  return [...items].sort(newestFirst);
}

/** A no-op returns the same items. */
export function moveGalleryItem<T extends FlaggableItem>(
  items: T[],
  id: string,
  afterId: string | null,
): T[] {
  const from = items.findIndex((i) => i.id === id);
  if (from < 0 || afterId === id) return items;
  const rest = items.filter((i) => i.id !== id);
  const at = afterId === null ? 0 : rest.findIndex((i) => i.id === afterId) + 1;
  if ((afterId !== null && at === 0) || at === from) return items;
  return [...rest.slice(0, at), items[from], ...rest.slice(at)];
}

/** Drops any a concurrent load already brought in. */
export function mergeGenerated<T extends FlaggableItem>(items: T[], fresh: T[]): T[] {
  const known = new Set(items.map((i) => i.id));
  return sortGalleryItems([...fresh.filter((i) => !known.has(i.id)), ...items]);
}

/** What was listed before a POST whose response may be lost. */
export interface NewRecordProbeBaseline {
  knownIds: ReadonlySet<string>;
  newestCreatedAt?: number;
}

export function newRecordProbeBaseline<T extends FlaggableItem>(
  loaded: T[],
  hasMore: boolean,
  knownIds: ReadonlySet<string>,
): NewRecordProbeBaseline {
  let newestCreatedAt: number | undefined;
  if (hasMore) {
    for (const item of loaded) {
      const timestamp = creationTime(item);
      if (newestCreatedAt === undefined || timestamp > newestCreatedAt) newestCreatedAt = timestamp;
    }
  }
  return { knownIds, newestCreatedAt };
}

// Paging during a pending POST can reveal older records with the same seed as
// the current compare cell. Dragging changes order_at, but never created_at.
export function recoveredGalleryItems<T extends FlaggableItem>(
  baseline: NewRecordProbeBaseline,
  items: T[],
): T[] {
  const seen = new Set(baseline.knownIds);
  return items.filter((item) => {
    if (seen.has(item.id)) return false;
    if (baseline.newestCreatedAt !== undefined && creationTime(item) <= baseline.newestCreatedAt) return false;
    seen.add(item.id);
    return true;
  });
}

/** The newest record is one that was not there before. */
export async function hasUnknownRecord<T extends FlaggableItem>(
  baseline: NewRecordProbeBaseline,
  fetchNewest: () => Promise<T[]>,
): Promise<boolean> {
  const [newest] = await fetchNewest();
  return newest !== undefined && !baseline.knownIds.has(newest.id);
}

/** Dropped once a key goes idle so the map stays small. */
const queues = new Map<string, Promise<unknown>>();

/** Click order per key; keys stay parallel. A rejection does not break the chain. */
export function serializeById<T>(key: string, task: () => Promise<T>): Promise<T> {
  const previous = queues.get(key);
  const run = previous ? previous.then(task, task) : task();
  const settled = run.then(
    () => {},
    () => {},
  );
  queues.set(key, settled);
  void settled.then(() => {
    if (queues.get(key) === settled) queues.delete(key);
  });
  return run;
}

export function removeGalleryItem<T extends FlaggableItem>(items: T[], id: string): T[] {
  return items.filter((i) => i.id !== id);
}

/** Attempts a page fetch may make before giving up, so a burst of actions cannot spin it. */
export const PAGE_MAX_ATTEMPTS = 4;

/** For a GET that REPLACES the strip: a response snapshotted before a drag or archive would revert
 * it. Retries rather than fails; null after `maxAttempts` keeps the optimistic state. */
export async function fetchWhileStable<T>(
  token: () => number,
  fetch: () => Promise<T>,
  maxAttempts: number = PAGE_MAX_ATTEMPTS,
): Promise<T | null> {
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const before = token();
    const result = await fetch();
    if (token() === before) return result;
  }
  return null;
}

/**
 * Archiving shortens the shelf mid-request, so a page at the old offset skips a record; count()
 * catches a drop, token() a mutation during it, and pending() the gap between those two.
 */
export async function fetchNextPage<T>(
  count: () => number,
  token: () => number,
  pending: () => number,
  fetchPage: (offset: number) => Promise<T>,
  maxAttempts: number = PAGE_MAX_ATTEMPTS,
): Promise<{ page: T; offset: number } | null> {
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const offset = count();
    const before = token();
    const page = await fetchPage(offset);
    if (pending() === 0 && count() === offset && token() === before) {
      return { page, offset };
    }
  }
  return null;
}

/** Falls to a neighbour so the preview never blanks while items show; remaining excludes it. */
export function nextSelectedId<T extends FlaggableItem>(
  remaining: T[],
  removedId: string,
  selectedId: string | null,
  removedIndex: number,
): string | null {
  if (selectedId !== removedId) return selectedId;
  if (remaining.length === 0) return null;
  return remaining[Math.min(Math.max(removedIndex, 0), remaining.length - 1)].id;
}
