// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type PointerEvent, useRef } from "react";
import { flushSync } from "react-dom";

/** Arming a lazy tooltip remounts what it wraps, and a press whose element is gone gives no click: wait for a moment without one. */
export function useArmBetweenPresses(armed: boolean, arm: () => void) {
  const timer = useRef(0);
  if (armed) return undefined;
  const schedule = (event: PointerEvent) => {
    window.clearTimeout(timer.current);
    // React also sends the events of the row's open menu or dialog here: a remount would close it.
    if (event.buttons !== 0 || !event.currentTarget.contains(event.target as Node)) return;
    // flushSync: a press that arrives next must already find the new element.
    timer.current = window.setTimeout(() => flushSync(arm));
  };
  return {
    onPointerEnter: schedule,
    onPointerMove: schedule,
    onPointerDown: () => window.clearTimeout(timer.current),
  };
}
