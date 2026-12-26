// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Holds every holiday decoration still while nobody can see it. Its time stops with it, so the snow goes on from
// the picture it left instead of jumping.

let heldAt: number | undefined;
let lost = 0;
const listeners = new Set<(held: boolean) => void>();

export function holidayHeld(): boolean {
  return heldAt !== undefined;
}

/** `now` (a performance.now() value) without the time spent held. */
export function holidayTime(now: number = performance.now()): number {
  return Math.min(now, heldAt ?? now) - lost;
}

export function onHolidayHold(listener: (held: boolean) => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Repeating a state changes nothing. */
export function holdHoliday(on: boolean): void {
  if (on === holidayHeld()) {
    return;
  }
  const now = performance.now();
  if (on) {
    heldAt = now;
  } else {
    lost += now - (heldAt ?? now);
    heldAt = undefined;
  }
  for (const listener of [...listeners]) {
    listener(on);
  }
}
