// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Sleeps between draws, not a rAF per frame: each main-thread frame restyles every CSS-animated element, even compositor-driven ones.

import { softwareCompositing } from "../chat-background/software-compositing.ts";
import {
  STEP_MS,
  compositorSteps,
  decorationName,
  endlessDecoration,
  stepEdge,
} from "./compositor-steps.ts";
import { holidayHeld, holidayTime, onHolidayHold } from "./hold.ts";

// Painting in software redraws the whole window for every holiday frame (#24446), so there it runs at half rate.
function softwarePaint(): boolean {
  const c = typeof document === "undefined" ? undefined : document.documentElement?.classList;
  if (!c) return false;
  return c.contains("webkit-cpu-paint") || c.contains("webkit-no-compositing") || softwareCompositing();
}

export function holidayFrameMs(): number {
  return softwarePaint() ? 1000 / 15 : 1000 / 30;
}

// Wake-up lead before a draw's vsync, calibrated to half a vsync (a fixed 10 ms woke 120 Hz draws twice).
const MAX_VSYNC_MS = 20;
const START_EARLY_MS = 8;
let early = START_EARLY_MS;
let prevTick = 0;
let wokeEarly = false;

type Frame = (now: number) => void;

// Infinite decoration CSS animations step with this clock while a canvas holds it, so they change only in frames
// already drawn; at the display rate, software compositing redrew their whole union in every frame between.
const RESCAN_TICKS = 15;
const locked = new Map<Animation, number>();
let sinceScan = RESCAN_TICKS;

function lockable(a: Animation): boolean {
  return a.playState === "running" && endlessDecoration(a);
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
    // Cancelled by a style change (reduced motion, palette switch, unmount): setting a time would revive it.
    if (a.playState !== "paused") {
      locked.delete(a);
      continue;
    }
    a.currentTime = offset + now;
  }
}

function releaseLocked(): void {
  const now = holidayTime();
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
// When the wake-up timer last fired. A rAF stamped before it was not held for a vsync: the frame started at once,
// stamped with the last vsync (headless and software-composited Chromium). There the stamp always reads early, so
// every draw cost a second, empty frame; on such a clock (`stale`) the draw follows the timer itself, with no lead.
let timerAt = Number.NEGATIVE_INFINITY;
let stale = false;
// Set when the timer already stepped the CSS animations for the coming draw. A time set on an animation inside a
// rAF callback makes Blink run one more main frame after it (a commit for nothing); set in the timer's task, it
// lands in the draw's own frame. Only on a stale clock, where that frame is sure to draw.
let stepped = false;

function stepSafely(now: number): void {
  try {
    stepLocked(holidayTime(now));
  } catch (err) {
    setTimeout(() => {
      throw err;
    });
  }
}

function draw(now: number): void {
  const time = holidayTime(now);
  for (const frame of [...subscribers]) {
    try {
      frame(time);
    } catch (err) {
      // Rethrown async: one broken canvas must not stop the others or the clock.
      setTimeout(() => {
        throw err;
      });
    }
  }
}

// Where the compositor steps the decorations, a canvas draws on the same grid and leaves them alone. Its frames go
// straight to the compositor (canvas-2d.ts), so it draws in the timer: a rAF would start a frame of the page, which
// restyles every decoration for nothing. Hidden, the rAF holds the next draw until the page is shown.
function scheduleOnGrid(now: number): void {
  const step = () => {
    raf = 0;
    last = stepEdge(performance.now());
    draw(last);
    schedule(performance.now());
  };
  timer = setTimeout(
    () => {
      timer = undefined;
      if (document.hidden) {
        raf = requestAnimationFrame(step);
      } else {
        step();
      }
    },
    Math.ceil(stepEdge(now) + STEP_MS - now),
  );
}

function schedule(now: number): void {
  const frameMs = holidayFrameMs();
  if (raf || timer !== undefined || subscribers.size === 0 || holidayHeld()) {
    return;
  }
  if (compositorSteps()) {
    scheduleOnGrid(now);
    return;
  }
  const wait = frameMs - 1 - (now - last) - early;
  if (wait <= 0) {
    raf = requestAnimationFrame(tick);
    return;
  }
  timer = setTimeout(() => {
    timer = undefined;
    if (subscribers.size > 0 && !raf) {
      timerAt = performance.now();
      if (stale) {
        stepSafely(timerAt);
        stepped = true;
      }
      raf = requestAnimationFrame(tick);
    }
  }, wait);
}

function tick(stamp: number): void {
  const frameMs = holidayFrameMs();
  raf = 0;
  if (!stale && stamp < timerAt) {
    stale = true;
    early = 0;
  }
  const now = stale ? Math.max(stamp, performance.now()) : stamp;
  const vsync = now - prevTick;
  const chained = wokeEarly;
  prevTick = now;
  wokeEarly = now - last < frameMs - 1;
  if (!wokeEarly) {
    // On a stale clock there is no vsync to wake ahead of: the lead stays 0.
    if (!stale && chained && vsync < MAX_VSYNC_MS) {
      early = Math.max(0, frameMs - 1 - (now - last) + vsync / 2);
    } else if (!stale && now - last >= frameMs * 1.5 - 1) {
      early = START_EARLY_MS;
    }
    last = now;
    draw(now);
  }
  if (!wokeEarly) {
    if (!stepped && subscribers.size > 0) {
      stepSafely(now);
    }
    stepped = false;
  }
  // From the clock, not the vsync: the draws and the dispatch delay come off the sleep.
  schedule(performance.now());
}

onHolidayHold((held) => {
  if (!held) {
    schedule(performance.now());
    return;
  }
  cancelAnimationFrame(raf);
  raf = 0;
  clearTimeout(timer);
  timer = undefined;
  stepped = false;
});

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
      timerAt = Number.NEGATIVE_INFINITY;
      stale = false;
      stepped = false;
      releaseLocked();
    }
  };
}

const ASLEEP_AFTER_TICKS = 2 * RESCAN_TICKS;

/** Run the clock for the CSS decorations alone: with snow and embers off, nothing else held them to its rate, and they
 *  redrew the window at the display's. It sleeps while none is running (reduced motion, a page without them). */
export function clockDecorations(): () => void {
  if (compositorSteps()) {
    return () => undefined;
  }
  let stop: (() => void) | undefined;
  let idle = 0;
  const frame = () => {
    idle = locked.size > 0 ? 0 : idle + 1;
    if (idle > ASLEEP_AFTER_TICKS) {
      stop?.();
      stop = undefined;
    }
  };
  const wake = () => {
    idle = 0;
    stop ??= onHolidayFrame(frame);
  };
  const onStart = (event: AnimationEvent) => {
    if (decorationName(event.animationName)) {
      wake();
    }
  };
  document.addEventListener("animationstart", onStart);
  wake();
  return () => {
    document.removeEventListener("animationstart", onStart);
    stop?.();
    stop = undefined;
  };
}
