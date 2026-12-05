// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * The instant {{$date}}, {{$time}} and {{$now}} resolve to in a chat's instructions.
 *
 * The system prompt opens the prompt, so a value that changes every second changes the prompt
 * near its first tokens on every message, and llama-server re-processes the whole conversation
 * instead of reusing its cache. Each chat keeps one instant until it is an hour old or the local
 * date changes, so a chat re-processes at most once an hour and {{$date}} stays exact.
 */

export const SYSTEM_PROMPT_CLOCK_REFRESH_MINUTES = 60;

/** Minutes a chat keeps its instant; "0" resolves on every send, as before. */
export const SYSTEM_PROMPT_CLOCK_MINUTES_KEY = "unsloth_system_prompt_clock_minutes";

// Bounds memory across many chats; an evicted chat just takes a fresh instant.
const MAX_PINNED_THREADS = 256;

const pinnedByThread = new Map<string, number>();

function refreshMinutes(): number {
  try {
    const raw = globalThis.localStorage?.getItem(SYSTEM_PROMPT_CLOCK_MINUTES_KEY);
    if (raw != null && raw.trim() !== "") {
      const minutes = Number(raw);
      if (Number.isFinite(minutes) && minutes >= 0) {
        return minutes;
      }
    }
  } catch {
    // Storage can be unavailable (private mode, tests); keep the default.
  }
  return SYSTEM_PROMPT_CLOCK_REFRESH_MINUTES;
}

function sameLocalDate(a: Date, b: Date): boolean {
  return (
    a.getFullYear() === b.getFullYear() &&
    a.getMonth() === b.getMonth() &&
    a.getDate() === b.getDate()
  );
}

export function systemPromptClock(
  threadId: string | null | undefined,
  now: Date = new Date(),
): Date {
  const windowMs = refreshMinutes() * 60_000;
  if (!threadId || windowMs <= 0) {
    return now;
  }
  const pinnedAt = pinnedByThread.get(threadId);
  if (pinnedAt !== undefined) {
    const pinned = new Date(pinnedAt);
    const age = now.getTime() - pinnedAt;
    if (age >= 0 && age < windowMs && sameLocalDate(pinned, now)) {
      return pinned;
    }
    pinnedByThread.delete(threadId);
  }
  pinnedByThread.set(threadId, now.getTime());
  if (pinnedByThread.size > MAX_PINNED_THREADS) {
    const oldest = pinnedByThread.keys().next().value;
    if (oldest !== undefined) pinnedByThread.delete(oldest);
  }
  return now;
}

/** Test hook: forget every chat's instant. */
export function resetSystemPromptClocks(): void {
  pinnedByThread.clear();
}
