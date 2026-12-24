// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { UNPAINTED_REOPEN_MS } from "./stream-pacing";

export type ToolOutputBuffer = {
  append(key: string, text: string): void;
  /** Writes everything held now; call before reading or clearing the store. */
  flush(): void;
};

/**
 * One store write per frame for a tool's live output. The write runs before that frame paints, so the
 * pane shows the same text it would with a write per event.
 */
export function createToolOutputBuffer(store: {
  has(key: string): boolean;
  append(key: string, text: string): void;
}): ToolOutputBuffer {
  const held = new Map<string, string>();
  let frame: number | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const flush = () => {
    if (frame !== undefined) cancelAnimationFrame(frame);
    if (timer !== undefined) clearTimeout(timer);
    frame = undefined;
    timer = undefined;
    const pending = [...held];
    held.clear();
    for (const [key, text] of pending) {
      // Cleared since: the clear covered this text too.
      if (store.has(key)) store.append(key, text);
    }
  };

  return {
    append(key, text) {
      // The first text opens the pane and its group, so it never waits.
      if (!store.has(key)) {
        held.delete(key);
        store.append(key, text);
        return;
      }
      held.set(key, (held.get(key) ?? "") + text);
      if (frame !== undefined) return;
      frame = requestAnimationFrame(flush);
      // A hidden tab paints no frames.
      timer = setTimeout(flush, UNPAINTED_REOPEN_MS);
    },
    flush,
  };
}
