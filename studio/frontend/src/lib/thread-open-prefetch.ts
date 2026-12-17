// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * A thread's opening read, started before the view that shows it asks. The Claw window learns its
 * thread from the claw's status at startup, well before Chat's runtime opens that thread, and by
 * then the read would wait behind the page's other startup requests (a browser keeps six at a time
 * per server). Chat registers the read it makes when it opens a thread; the claw names the thread.
 * The runtime takes the read once, if it is recent; otherwise it reads as usual.
 */

type Read = Promise<unknown>;

/** Older than this, a started read is not used (the runtime reads again). */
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
  // Its failure is the runtime's to handle when it takes the read.
  read.catch(() => undefined);
  started = { threadId, at: performance.now(), read };
}

/** The thread a view is about to open (the claw's, when the window is the page shown). */
export function expectThreadOpen(threadId: string): void {
  expected = { threadId, at: performance.now() };
  startIfReady();
}

/** The read Chat's runtime makes when it opens a thread; null unregisters. */
export function setThreadOpenReader(next: ((threadId: string) => Read) | null): void {
  reader = next;
  startIfReady();
}

/** The read started for `threadId`, once and while recent; null when there is none. */
export function takeThreadOpen(threadId: string): Read | null {
  const read = started;
  if (!read || read.threadId !== threadId) return null;
  started = null;
  return performance.now() - read.at <= THREAD_OPEN_MAX_AGE_MS ? read.read : null;
}
