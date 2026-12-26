// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const REREAD_DELAYS_MS = [3_000, 8_000, 20_000];

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve();
    const done = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal.addEventListener("abort", done, { once: true });
  });
}

/** Reads a size list again, behind the shown one, until its slow details have arrived. */
export async function rereadPendingExtras<
  T extends { extras_pending?: boolean },
>(
  first: T,
  read: () => Promise<T>,
  apply: (answer: T) => void,
  signal: AbortSignal,
  delaysMs: readonly number[] = REREAD_DELAYS_MS,
): Promise<void> {
  let answer = first;
  for (const ms of delaysMs) {
    if (!answer.extras_pending) return;
    await pause(ms, signal);
    if (signal.aborted) return;
    try {
      answer = await read();
    } catch {
      // The list on screen stays; the next round asks again.
      continue;
    }
    if (signal.aborted) return;
    if (!answer.extras_pending) apply(answer);
  }
}
