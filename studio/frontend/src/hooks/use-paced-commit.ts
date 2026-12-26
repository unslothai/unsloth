// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLayoutEffect, useState } from "react";

// Up to here a drag still changes the page 10 times a second, so an ordinary computer keeps its live preview.
export const LIVE_COST_MS = 100;
export const REST_MS = 100;

/** Hands a drag's values to the page: at each frame while that is cheap, else when the drag pauses. */
export function createPacedCommit() {
  let pending: (() => void) | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let drawing = false;
  let last = 0;
  // The cheaper of the last two, so that one busy moment or a costly first step keeps the preview live.
  let cost = 0;
  let drag = 0;

  const flush = () => {
    clearTimeout(timer);
    const commit = pending;
    pending = null;
    commit?.();
    return commit !== null;
  };
  const draw = () => {
    const start = performance.now();
    const own = drag;
    if (!flush()) return;
    drawing = true;
    requestAnimationFrame(() => {
      // A task posted from a frame runs once that frame is painted.
      const painted = new MessageChannel();
      painted.port1.onmessage = () => {
        painted.port1.close();
        if (own !== drag) return;
        const spent = performance.now() - start;
        cost = Math.min(last, spent);
        last = spent;
        drawing = false;
        if (cost <= LIVE_COST_MS) draw();
      };
      painted.port2.postMessage(null);
    });
  };
  return {
    next(commit: () => void) {
      pending = commit;
      clearTimeout(timer);
      if (!drawing && cost <= LIVE_COST_MS) draw();
      else timer = setTimeout(draw, REST_MS);
    },
    /** The drag is over: its last value goes out now, and the next drag measures anew. */
    end() {
      flush();
      drag += 1;
      drawing = false;
      last = 0;
      cost = 0;
    },
  };
}

export function usePacedCommit() {
  const [paced] = useState(createPacedCommit);
  // Leaving the page runs no cleanup and stops the timers.
  useLayoutEffect(() => {
    window.addEventListener("pagehide", paced.end);
    document.addEventListener("visibilitychange", paced.end);
    return () => {
      window.removeEventListener("pagehide", paced.end);
      document.removeEventListener("visibilitychange", paced.end);
      paced.end();
    };
  }, [paced]);
  return paced;
}
