// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type TrimmedToolResult = {
  size: number;
  media?: boolean;
};

export type FullToolResultEntry =
  | { status: "loading" }
  | { status: "failed" }
  | { status: "loaded"; result: unknown; size: number };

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
    for (const [old, item] of entries) {
      if (total <= FULL_TOOL_RESULT_CACHE_BYTES) break;
      if (item.status !== "loaded" || old === key || retained.has(old)) continue;
      entries.delete(old);
      total -= item.size;
    }
  }
  for (const listener of [...listeners]) listener();
}

export function retainFullToolResult(key: string): () => void {
  retained.set(key, (retained.get(key) ?? 0) + 1);
  return () => {
    const count = (retained.get(key) ?? 1) - 1;
    if (count > 0) retained.set(key, count);
    else retained.delete(key);
  };
}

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
