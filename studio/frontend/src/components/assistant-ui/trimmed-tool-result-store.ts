// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The server's mark on a tool-call part whose result it sent as a preview (core/chat_display.py). */
export type TrimmedToolResult = {
  /** Bytes of the full result. */
  size: number;
  /** Images or a widget were left out of the preview. */
  media?: boolean;
};

export type FullToolResultEntry =
  | { status: "loading" }
  | { status: "failed" }
  | { status: "loaded"; result: unknown; size: number };

/** Loaded results kept for cards that close and open again; the oldest go first past this. */
export const FULL_TOOL_RESULT_CACHE_BYTES = 64 * 1024 * 1024;

const entries = new Map<string, FullToolResultEntry>();
const listeners = new Set<() => void>();
/** Results a mounted card shows: never dropped, or the card would load it again. */
const retained = new Map<string, number>();

export function trimmedToolResultOf(part: unknown): TrimmedToolResult | null {
  const mark = (part as { resultTrimmed?: unknown } | null)?.resultTrimmed;
  if (!mark || typeof mark !== "object") return null;
  const size = (mark as { size?: unknown }).size;
  return typeof size === "number" && Number.isFinite(size) && size >= 0
    ? (mark as TrimmedToolResult)
    : null;
}

export function subscribeFullToolResults(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function fullToolResult(key: string): FullToolResultEntry | undefined {
  return entries.get(key);
}

function set(key: string, entry: FullToolResultEntry): void {
  entries.delete(key);
  entries.set(key, entry);
  if (entry.status === "loaded") {
    let total = 0;
    for (const item of entries.values()) if (item.status === "loaded") total += item.size;
    // Map order is insertion order: the first loaded entries are the oldest.
    for (const [old, item] of entries) {
      if (total <= FULL_TOOL_RESULT_CACHE_BYTES) break;
      if (item.status !== "loaded" || old === key || retained.has(old)) continue;
      entries.delete(old);
      total -= item.size;
    }
  }
  for (const listener of [...listeners]) listener();
}

/** Keeps a result while a card shows it. */
export function retainFullToolResult(key: string): () => void {
  retained.set(key, (retained.get(key) ?? 0) + 1);
  return () => {
    const count = (retained.get(key) ?? 1) - 1;
    if (count > 0) retained.set(key, count);
    else retained.delete(key);
  };
}

/** One request per result at a time; a failed one can be asked again. */
export function loadFullToolResult(
  key: string,
  size: number,
  fetchResult: () => Promise<unknown>,
): void {
  const current = entries.get(key);
  if (current && current.status !== "failed") return;
  set(key, { status: "loading" });
  fetchResult().then(
    (result) => set(key, { status: "loaded", result, size }),
    () => set(key, { status: "failed" }),
  );
}
