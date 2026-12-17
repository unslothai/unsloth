// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Sleeps between draws, not a rAF per frame: each main-thread frame restyles every CSS-animated element, even compositor-driven ones.

const FPS = 30;
const FRAME_MS = 1000 / FPS;
// Wake-up lead before a draw's vsync, calibrated to half a vsync (a fixed 10 ms woke 120 Hz draws twice).
const MAX_VSYNC_MS = 20;
const START_EARLY_MS = 8;
let early = START_EARLY_MS;
let prevTick = 0;
let wokeEarly = false;

type Frame = (now: number) => void;

const subscribers = new Set<Frame>();
let raf = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
let last = 0;

function schedule(now: number): void {
  if (raf || timer !== undefined || subscribers.size === 0) {
    return;
  }
  const wait = FRAME_MS - 1 - (now - last) - early;
  if (wait <= 0) {
    raf = requestAnimationFrame(tick);
    return;
  }
  timer = setTimeout(() => {
    timer = undefined;
    if (subscribers.size > 0 && !raf) {
      raf = requestAnimationFrame(tick);
    }
  }, wait);
}

function tick(now: number): void {
  raf = 0;
  const vsync = now - prevTick;
  const chained = wokeEarly;
  prevTick = now;
  wokeEarly = now - last < FRAME_MS - 1;
  if (!wokeEarly) {
    if (chained && vsync < MAX_VSYNC_MS) {
      early = Math.max(0, FRAME_MS - 1 - (now - last) + vsync / 2);
    } else if (now - last >= FRAME_MS * 1.5 - 1) {
      early = START_EARLY_MS;
    }
    last = now;
    for (const frame of [...subscribers]) {
      try {
        frame(now);
      } catch (err) {
        // Reported, not thrown: one broken canvas must not stop the others or the clock.
        setTimeout(() => {
          throw err;
        });
      }
    }
  }
  // From the clock, not the vsync: the draws and the dispatch delay come off the sleep.
  schedule(performance.now());
}

export function onHolidayFrame(frame: Frame): () => void {
  subscribers.add(frame);
  schedule(performance.now());
  return () => {
    subscribers.delete(frame);
    if (subscribers.size === 0) {
      wokeEarly = false;
      early = START_EARLY_MS;
      cancelAnimationFrame(raf);
      raf = 0;
      clearTimeout(timer);
      timer = undefined;
    }
  };
}
