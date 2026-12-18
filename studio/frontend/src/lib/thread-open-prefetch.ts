// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A thread's opening read started early (browsers queue six requests per server); the runtime takes it once if recent. */

type Read = Promise<unknown>;

export const THREAD_OPEN_MAX_AGE_MS = 5_000;

let reader: ((threadId: string) => Read) | null = null;
let expected: { threadId: string; at: number } | null = null;
let started: { threadId: string; at: number; read: Read } | null = null;

function startIfReady(): void {
  if (!reader || !expected) return;
  const { threadId, at } = expected;
  expected = null;
  if (performance.now() - at > THREAD_OPEN_MAX_AGE_MS) return;
  const read = reader(threadId);
  read.catch(() => undefined);
  started = { threadId, at: performance.now(), read };
}

export function expectThreadOpen(threadId: string): void {
  expected = { threadId, at: performance.now() };
  startIfReady();
}

export function setThreadOpenReader(next: ((threadId: string) => Read) | null): void {
  reader = next;
  startIfReady();
}

export function takeThreadOpen(threadId: string): Read | null {
  const read = started;
  if (!read || read.threadId !== threadId) return null;
  started = null;
  return performance.now() - read.at <= THREAD_OPEN_MAX_AGE_MS ? read.read : null;
}
