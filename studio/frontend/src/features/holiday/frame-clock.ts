// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Sleep between draws: per-frame rAF restyles CSS animations.

import { softwareCompositing } from "../chat-background/software-compositing.ts";
import {
  STEP_MS,
  compositorSteps,
  decorationName,
  endlessDecoration,
  stepEdge,
} from "./compositor-steps.ts";
import { holidayHeld, holidayTime, onHolidayHold } from "./hold.ts";

// Software painting redraws the window: half rate (#24446).
function softwarePaint(): boolean {
  const c = typeof document === "undefined" ? undefined : document.documentElement?.classList;
  if (!c) return false;
  return c.contains("webkit-cpu-paint") || c.contains("webkit-no-compositing") || softwareCompositing();
}

export function holidayFrameMs(): number {
  return softwarePaint() ? 1000 / 15 : 1000 / 30;
}

const MAX_VSYNC_MS = 20;
const START_EARLY_MS = 8;
let early = START_EARLY_MS;
let prevTick = 0;
let wokeEarly = false;

type Frame = (now: number) => void;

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
    // A style change cancelled this animation; setting its time would revive it.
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
// Last timer wake. A rAF stamped before it wasn't vsync-held (stale clock), so draw from the timer.
let timerAt = Number.NEGATIVE_INFINITY;
let stale = false;
// Timer pre-stepped: stepping in rAF costs Blink a frame.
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
      setTimeout(() => {
        throw err;
      });
    }
  }
}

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
