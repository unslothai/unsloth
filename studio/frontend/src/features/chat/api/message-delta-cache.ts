// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DELTA_THREAD_MAX_CHARS = 8 * 1024 * 1024;
export const DELTA_TOTAL_MAX_CHARS = 24 * 1024 * 1024;

export type DeltaAnswer<T extends { id: string }> = {
  ids: string[];
  messages: T[];
  digests: Record<string, string>;
};

type Kept<T> = { digest: string; row: T; chars: number };
type Entry<T> = { epoch: number; rows: Map<string, Kept<T>>; chars: number };

export type DeltaSnapshot<T> = ReadonlyMap<string, Kept<T>>;

const kept = new Map<string, Entry<unknown>>();

function cacheKey(threadId: string, view: string): string {
  return `${view}\u0000${threadId}`;
}

export function deltaSnapshot<T>(
  threadId: string,
  view: string,
  epoch: number,
): DeltaSnapshot<T> {
  const entry = kept.get(cacheKey(threadId, view)) as Entry<T> | undefined;
  if (!entry || entry.epoch !== epoch) return new Map();
  return entry.rows;
}

export function knownDigests<T>(snapshot: DeltaSnapshot<T>): Record<string, string> {
  const known: Record<string, string> = {};
  for (const [id, { digest }] of snapshot) known[id] = digest;
  return known;
}

/** The full list, or null when an id is in neither the answer nor the snapshot. */
export function mergeDelta<T extends { id: string }>(
  snapshot: DeltaSnapshot<T>,
  answer: DeltaAnswer<T>,
  answerChars: number,
): { rows: T[]; kept: Map<string, Kept<T>>; chars: number } | null {
  const fresh = new Map(answer.messages.map((row) => [row.id, row]));
  const each = answer.messages.length > 0 ? answerChars / answer.messages.length : 0;
  const rows: T[] = [];
  const next = new Map<string, Kept<T>>();
  let chars = 0;
  for (const id of answer.ids) {
    const row = fresh.get(id);
    if (row !== undefined) {
      const digest = answer.digests[id];
      if (typeof digest !== "string") return null;
      rows.push(row);
      next.set(id, { digest, row, chars: each });
      chars += each;
      continue;
    }
    const old = snapshot.get(id);
    if (!old) return null;
    rows.push(old.row);
    next.set(id, old);
    chars += old.chars;
  }
  return { rows, kept: next, chars };
}

export function rememberDelta<T>(
  threadId: string,
  view: string,
  epoch: number,
  rows: Map<string, Kept<T>>,
  chars: number,
): boolean {
  const key = cacheKey(threadId, view);
  kept.delete(key);
  if (chars > DELTA_THREAD_MAX_CHARS) return false;
  kept.set(key, { epoch, rows, chars } as Entry<unknown>);
  let total = 0;
  for (const entry of kept.values()) total += entry.chars;
  for (const [old, entry] of kept) {
    if (total <= DELTA_TOTAL_MAX_CHARS || old === key) break;
    kept.delete(old);
    total -= entry.chars;
  }
  return true;
}

export function forgetDelta(threadId: string | null): void {
  if (threadId === null) {
    kept.clear();
    return;
  }
  for (const key of [...kept.keys()]) {
    if (key.endsWith(`\u0000${threadId}`)) kept.delete(key);
  }
}
