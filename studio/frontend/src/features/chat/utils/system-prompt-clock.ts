// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// {{$date}}/{{$time}}/{{$now}} resolve to one instant per chat, refreshed hourly or on a new local
// date: a per-second value changes the prompt's first tokens and defeats llama-server's prompt cache.

export const SYSTEM_PROMPT_CLOCK_REFRESH_MINUTES = 60;

// "0" resolves on every send.
export const SYSTEM_PROMPT_CLOCK_MINUTES_KEY = "unsloth_system_prompt_clock_minutes";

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
    // storage unavailable: keep the default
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

export function resetSystemPromptClocks(): void {
  pinnedByThread.clear();
}
