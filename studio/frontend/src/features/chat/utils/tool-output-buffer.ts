// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { UNPAINTED_REOPEN_MS } from "./stream-pacing";

export type ToolOutputBuffer = {
  append(key: string, text: string): void;
  /** Flush before read or clear. */
  flush(): void;
};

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
      if (store.has(key)) store.append(key, text);
    }
  };

  return {
    append(key, text) {
      if (!store.has(key)) {
        held.delete(key);
        store.append(key, text);
        return;
      }
      held.set(key, (held.get(key) ?? "") + text);
      if (frame !== undefined) return;
      frame = requestAnimationFrame(flush);
      // Hidden tabs skip rAF.
      timer = setTimeout(flush, UNPAINTED_REOPEN_MS);
    },
    flush,
  };
}
