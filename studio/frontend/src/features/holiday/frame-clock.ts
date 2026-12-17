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
// Wake this far before a draw is due, so the frame requested then still lands on the vsync the
// every-frame loop drew on.
const EARLY_MS = 10;

type Frame = (now: number) => void;

const subscribers = new Set<Frame>();
let raf = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
let last = 0;

function schedule(now: number): void {
  if (raf || timer !== undefined || subscribers.size === 0) {
    return;
  }
  const wait = FRAME_MS - 1 - (now - last) - EARLY_MS;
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
  if (now - last >= FRAME_MS - 1) {
    last = now;
    for (const frame of [...subscribers]) {
      frame(now);
    }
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
