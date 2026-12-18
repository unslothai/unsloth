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

// The decorations' infinite CSS animations (lights, glints, the fireplace's breathing, ornaments) are
// stepped from this clock while a canvas holds it, so they change in the frames the canvases already
// draw. Left to the compositor they ran at the display rate, and every frame in between was another
// composite of the whole union of the moving parts: on software compositing (no GPU, CI) that doubled
// the frames, each spanning the sidebar to the composer.
const LOCK_PREFIXES = ["holiday-", "deco-", "fireside-"];
const RESCAN_TICKS = 15;
const locked = new Map<Animation, number>();
let sinceScan = RESCAN_TICKS;

function lockable(a: Animation): boolean {
  const name = (a as Partial<CSSAnimation>).animationName;
  return (
    typeof name === "string" &&
    LOCK_PREFIXES.some((p) => name.startsWith(p)) &&
    a.playState === "running" &&
    a.effect?.getComputedTiming().iterations === Number.POSITIVE_INFINITY
  );
}

function stepLocked(now: number): void {
  if (typeof document === "undefined" || !document.getAnimations) {
    return;
  }
  if (++sinceScan >= RESCAN_TICKS) {
    sinceScan = 0;
    for (const a of document.getAnimations()) {
      if (!locked.has(a) && lockable(a)) {
        locked.set(a, (Number(a.currentTime) || 0) - now);
        a.pause();
      }
    }
  }
  for (const [a, offset] of locked) {
    // A style change (reduced motion, a palette switch, an unmount) cancels it: forget it, and never
    // set a time on it, which would bring its effect back.
    if (a.playState !== "paused") {
      locked.delete(a);
      continue;
    }
    a.currentTime = offset + now;
  }
}

function releaseLocked(): void {
  const now = performance.now();
  for (const [a, offset] of locked) {
    if (a.playState === "paused") {
      a.currentTime = offset + now;
      a.play();
    }
  }
  locked.clear();
  sinceScan = RESCAN_TICKS;
}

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
        // Rethrown async: one broken canvas must not stop the others or the clock.
        setTimeout(() => {
          throw err;
        });
      }
    }
  }
  if (!wokeEarly && subscribers.size > 0) {
    try {
      stepLocked(now);
    } catch (err) {
      setTimeout(() => {
        throw err;
      });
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
      releaseLocked();
    }
  };
}
