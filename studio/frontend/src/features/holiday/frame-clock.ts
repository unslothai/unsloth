// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// One 30 fps clock for the holiday canvases (snow, embers). Each used to request every animation
// frame and skip every other one, so the page ran a main-thread frame at the display rate, and on
// each of those Chromium restyles every element with a running CSS animation (the lights' bulbs, the
// composer frost glints) even when the compositor animates them. Sleeping between draws, on one
// shared wake-up, keeps the draws on the same vsyncs and halves (60 Hz) or quarters (120 Hz) the
// main-thread frames.

const FPS = 30;
const FRAME_MS = 1000 / FPS;
// Wake half a vsync before a draw is due, so the frame requested then lands on the vsync the
// every-frame loop drew on. Starts at half a 60 Hz vsync; a wake-up that still came a vsync early
// measures the real one (a flat 10 ms woke every 120 Hz draw twice).
const MAX_VSYNC_MS = 20;
let early = 8;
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
      early = vsync / 2;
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
    // The draws' own time comes off the sleep.
    schedule(performance.now());
    return;
  }
  schedule(now);
}

/** Calls `frame` with the rAF timestamp about 30 times a second; returns the unsubscribe. */
export function onHolidayFrame(frame: Frame): () => void {
  subscribers.add(frame);
  schedule(performance.now());
  return () => {
    subscribers.delete(frame);
    if (subscribers.size === 0) {
      cancelAnimationFrame(raf);
      raf = 0;
      clearTimeout(timer);
      timer = undefined;
    }
  };
}
