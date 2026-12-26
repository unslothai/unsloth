// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Publish only that something changed, never ids or text.
export const CHAT_HISTORY_REVISION_KEY = "unsloth_chat_history_revision";

export const CROSS_TAB_REVISION_DEBOUNCE_MS = 500;

let revisionWriteTimer: ReturnType<typeof setTimeout> | null = null;

export function isCoalescedHistoryEvent(event: Event): boolean {
  return (event as CustomEvent<{ coalesce?: boolean }>).detail?.coalesce === true;
}

/** Chunk saves must not push back a pending structural run. */
export function createHistoryRefreshDebounce(
  run: () => void,
  structuralMs: number,
  streamMs: number,
): { onEvent: (event: Event) => void; cancel: () => void } {
  let timer: ReturnType<typeof setTimeout> | null = null;
  let structuralPending = false;
  const cancel = () => {
    if (timer !== null) {
      clearTimeout(timer);
    }
    timer = null;
    structuralPending = false;
  };
  return {
    onEvent(event) {
      const coalesced = isCoalescedHistoryEvent(event);
      if (coalesced && structuralPending) {
        return;
      }
      cancel();
      structuralPending = !coalesced;
      timer = setTimeout(
        () => {
          timer = null;
          structuralPending = false;
          run();
        },
        coalesced ? streamMs : structuralMs,
      );
    },
    cancel,
  };
}

function storage(): Storage | null {
  try {
    if (typeof window === "undefined") return null;
    return window.localStorage;
  } catch {
    return null;
  }
}

function writeRevision(): void {
  const store = storage();
  if (!store) return;
  try {
    store.setItem(CHAT_HISTORY_REVISION_KEY, `${Date.now()}.${Math.random()}`);
  } catch {
    // A full quota costs one stale open, not correctness: other tabs revalidate anyway.
  }
}

function clearPending(): boolean {
  if (revisionWriteTimer === null) return false;
  clearTimeout(revisionWriteTimer);
  revisionWriteTimer = null;
  return true;
}

export function publishChatHistoryRevision(coalesce: boolean): void {
  if (!coalesce) {
    clearPending();
    writeRevision();
    return;
  }
  clearPending();
  revisionWriteTimer = setTimeout(() => {
    revisionWriteTimer = null;
    writeRevision();
  }, CROSS_TAB_REVISION_DEBOUNCE_MS);
}

export function flushChatHistoryRevision(): void {
  if (clearPending()) writeRevision();
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", flushChatHistoryRevision);
}
