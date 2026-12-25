// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

const g = globalThis as Record<string, unknown>;
let now = 0;
let vsync = 1000 / 60;
let nextId = 1;
const frames = new Map<number, (t: number) => void>();
const timers = new Map<number, { due: number; fn: () => void }>();
let rafRequests = 0;
let slack = 0;
let quantum = 0;
const reported: unknown[] = [];
g.performance = { now: () => now };
g.requestAnimationFrame = (fn: (t: number) => void) => {
  rafRequests++;
  frames.set(nextId, fn);
  return nextId++;
};
g.cancelAnimationFrame = (id: number) => frames.delete(id);
g.setTimeout = (fn: () => void, ms = 0) => {
  timers.set(nextId, { due: now + ms + slack, fn });
  return nextId++;
};
g.clearTimeout = (id: number | undefined) =>
  id !== undefined && timers.delete(id);

function run(ms: number): void {
  const end = now + ms;
  let next = Math.ceil(now / vsync + 1e-9) * vsync;
  while (next <= end) {
    for (const [id, t] of [...timers]) {
      if (t.due <= next) {
        timers.delete(id);
        now = t.due;
        try {
          t.fn();
        } catch (err) {
          reported.push(err);
        }
      }
    }
    now = next;
    const due = [...frames];
    frames.clear();
    for (const [, fn] of due) {
      fn(quantum ? Math.round(now / quantum) * quantum : now);
    }
    next += vsync;
  }
  now = end;
}

const { clockDecorations, onHolidayFrame } = await import(
  "../src/features/holiday/frame-clock.ts"
);
const compositing = await import("../src/features/chat-background/software-compositing.ts");

test("the holiday clock draws about 30 times a second and wakes the main thread only to draw", () => {
  for (const [hz, drawMs] of [
    [60, 0],
    [120, 0],
    [144, 0],
    [240, 0],
    [75, 0],
    [90, 0],
    [100, 0],
    [165, 0],
    [200, 0],
    [60, 12],
    [120, 12],
  ]) {
    vsync = 1000 / hz;
    const draws: number[] = [];
    rafRequests = 0;
    const stop = onHolidayFrame((t) => {
      draws.push(t);
      now += drawMs;
    });
    const a = onHolidayFrame(() => undefined);
    run(2000);
    stop();
    a();
    // Draws land on the first vsync at least 32.3 ms after the last one.
    const expected = 2000 / (Math.ceil((1000 / 30 - 1) / vsync - 1e-9) * vsync);
    assert.ok(
      draws.length >= expected - 2 && draws.length <= expected + 1,
      `${hz} Hz: ${draws.length} draws, want about ${expected}`,
    );
    for (let i = 1; i < draws.length; i++) {
      const gap = draws[i] - draws[i - 1];
      assert.ok(
        gap >= 1000 / 30 - 1 && gap < 1000 / 30 + vsync,
        `${hz} Hz gap ${gap}`,
      );
    }
    assert.ok(
      rafRequests <= draws.length + 2,
      `${hz} Hz: ${rafRequests} rAF for ${draws.length} draws`,
    );
    assert.equal(
      frames.size + timers.size,
      0,
      `${hz} Hz: clock still scheduled after the last unsubscribe`,
    );
  }
});

test("a move to a slower display recalibrates the wake-up", () => {
  const draws: number[] = [];
  const stop = onHolidayFrame((t) => draws.push(t));
  vsync = 1000 / 144;
  run(1000);
  vsync = 1000 / 60;
  // Past the half-vsync lead a 144 Hz calibration leaves, on 1 ms timestamps (a miss is exactly 50 ms).
  slack = 4;
  quantum = 1;
  draws.length = 0;
  run(2000);
  slack = 0;
  quantum = 0;
  stop();
  assert.ok(draws.length >= 56, `${draws.length} draws in 2 s at 60 Hz`);
});

test("a subscriber that throws does not stop the clock for the others", () => {
  vsync = 1000 / 60;
  let calls = 0;
  const bad = onHolidayFrame(() => {
    throw new Error("draw failed");
  });
  const good = onHolidayFrame(() => calls++);
  run(1000);
  bad();
  good();
  run(100);
  assert.ok(calls >= 29, `${calls} draws`);
  assert.equal(reported.length, calls);
  assert.equal(frames.size + timers.size, 0);
});

test("a subscriber that unsubscribes inside its frame stops the clock", () => {
  vsync = 1000 / 60;
  let calls = 0;
  const stop: () => void = onHolidayFrame(() => {
    calls++;
    stop();
  });
  run(500);
  assert.equal(calls, 1);
  assert.equal(frames.size + timers.size, 0);
});

test("the decorations' infinite CSS animations step with the clock's draws and resume on the compositor after", () => {
  vsync = 1000 / 60;
  const fake = (animationName: string, iterations: number) => {
    const a = {
      animationName,
      playState: "running",
      currentTime: 400 as number | null,
      sets: 0,
      effect: { getComputedTiming: () => ({ iterations }) },
      pause() {
        a.playState = "paused";
      },
      play() {
        a.playState = "running";
      },
    };
    return a;
  };
  const lights = fake("holiday-twinkle", Number.POSITIVE_INFINITY);
  const glow = fake("fireside-breathe", Number.POSITIVE_INFINITY);
  const dialog = fake("holiday-dialog-fade", 1);
  const other = fake("spin", Number.POSITIVE_INFINITY);
  const all = [lights, glow, dialog, other];
  for (const a of all) {
    let t = a.currentTime;
    Object.defineProperty(a, "currentTime", {
      get: () => t,
      set: (v: number) => {
        t = v;
        a.sets++;
      },
    });
  }
  g.document = { getAnimations: () => all };
  try {
    let draws = 0;
    const stop = onHolidayFrame(() => draws++);
    const start = now;
    run(1000);
    assert.equal(lights.playState, "paused");
    assert.equal(glow.playState, "paused");
    assert.equal(
      dialog.playState,
      "running",
      "a finite animation is left alone",
    );
    assert.equal(other.playState, "running", "an app animation is left alone");
    assert.equal(other.sets + dialog.sets, 0);
    assert.ok(
      Math.abs(lights.sets - draws) <= 1,
      `${lights.sets} steps for ${draws} draws`,
    );
    const advanced = Number(lights.currentTime) - 400;
    assert.ok(
      advanced > now - start - 1000 / 30 - vsync && advanced <= now - start,
      `advanced ${advanced} in ${now - start} ms`,
    );
    // A style change cancels it: no time is ever set on it again.
    glow.playState = "idle";
    const glowSets = glow.sets;
    run(500);
    assert.equal(glow.sets, glowSets);
    const lightSets = lights.sets;
    stop();
    assert.equal(lights.sets, lightSets + 1);
    const resumed = Number(lights.currentTime) - 400;
    assert.ok(
      resumed > now - start - 1000 / 30 - vsync && resumed <= now - start,
      `resumed at ${resumed} after ${now - start} ms`,
    );
    assert.equal(
      lights.playState,
      "running",
      "handed back to the compositor once nothing draws",
    );
    assert.equal(frames.size + timers.size, 0);
  } finally {
    g.document = undefined;
  }
});

test("painting in software halves the holiday clock; with a GPU it stays at 30 a second", () => {
  const classes = new Set<string>();
  g.__UNSLOTH_SOFTWARE_COMPOSITING__ = false;
  g.document = { documentElement: { classList: { contains: (c: string) => classes.has(c) } } };
  try {
    vsync = 1000 / 120;
    const count = (cls: string | null): number => {
      classes.clear();
      if (cls) classes.add(cls);
      const draws: number[] = [];
      const stop = onHolidayFrame((t) => draws.push(t));
      run(2000);
      stop();
      return draws.length;
    };
    const gpu = count(null);
    assert.ok(gpu >= 56 && gpu <= 61, `GPU: ${gpu} draws in 2 s`);
    for (const cls of ["webkit-no-compositing", "webkit-cpu-paint"]) {
      const n = count(cls);
      assert.ok(n >= 28 && n <= 31, `${cls}: ${n} draws in 2 s`);
    }
    g.__UNSLOTH_SOFTWARE_COMPOSITING__ = true;
    const { resetSoftwareCompositing } = compositing;
    resetSoftwareCompositing();
    const sw = count(null);
    assert.ok(sw >= 28 && sw <= 31, `software compositing: ${sw} draws in 2 s`);
  } finally {
    delete g.document;
    delete g.__UNSLOTH_SOFTWARE_COMPOSITING__;
    compositing.resetSoftwareCompositing();
  }
});

test("ember drag follows elapsed time, so the 15 a second clock moves embers like the 30 a second one", async () => {
  const { emberDrag30 } = await import("../src/features/holiday/fireside-embers.ts");
  assert.deepEqual(emberDrag30(1 / 30), [0.96, 0.995, 0.97]);
  const half = emberDrag30(1 / 15);
  const [s30, e30, x30] = emberDrag30(1 / 30);
  for (const [got, want] of [[half[0], s30 ** 2], [half[1], e30 ** 2], [half[2], x30 ** 2]])
    assert.ok(Math.abs(got - want) < 1e-12);
});

// Headless and software-composited Chromium start a requested frame at once and stamp it with the last vsync, so
// the stamp predates the wake-up timer: every draw used to read as early and cost a second, empty frame.
function runStale(ms: number, onFrame: (inFrame: boolean) => void = () => undefined): void {
  const end = now + ms;
  let grid = Math.ceil(now / vsync) * vsync;
  const deliver = (stamp: number) => {
    const due = [...frames];
    frames.clear();
    onFrame(true);
    for (const [, fn] of due) fn(stamp);
    onFrame(false);
  };
  for (;;) {
    let next: [number, { due: number; fn: () => void }] | undefined;
    for (const entry of timers) if (!next || entry[1].due < next[1].due) next = entry;
    const timerDue = next ? next[1].due : Number.POSITIVE_INFINITY;
    const frameDue = frames.size ? grid : Number.POSITIVE_INFINITY;
    if (Math.min(timerDue, frameDue) > end) break;
    if (frameDue <= timerDue) {
      now = grid;
      deliver(grid);
    } else if (next) {
      timers.delete(next[0]);
      now = next[1].due;
      next[1].fn();
      if (frames.size) {
        now += 1;
        deliver(Math.floor(now / vsync) * vsync);
      }
    }
    while (grid <= now) grid += vsync;
  }
  now = end;
}

test("on a clock whose frames start at once with a stale stamp, each draw is one frame and the CSS steps land in it", () => {
  vsync = 1000 / 60;
  let inFrame = false;
  let setsInFrame = 0;
  const lights = {
    animationName: "holiday-twinkle",
    playState: "running",
    t: 0 as number,
    sets: 0,
    effect: { getComputedTiming: () => ({ iterations: Number.POSITIVE_INFINITY }) },
    pause() {
      lights.playState = "paused";
    },
    play() {
      lights.playState = "running";
    },
    get currentTime() {
      return lights.t;
    },
    set currentTime(v: number) {
      lights.t = v;
      lights.sets++;
      if (inFrame) setsInFrame++;
    },
  };
  g.document = { getAnimations: () => [lights] };
  try {
    const draws: number[] = [];
    rafRequests = 0;
    const stop = onHolidayFrame((t) => draws.push(t));
    runStale(2000, (f) => {
      inFrame = f;
    });
    stop();
    assert.ok(draws.length >= 56 && draws.length <= 61, `${draws.length} draws in 2 s`);
    for (let i = 2; i < draws.length; i++) {
      const gap = draws[i] - draws[i - 1];
      assert.ok(gap >= 1000 / 30 - 1 && gap < 1000 / 30 + 3, `gap ${gap}`);
    }
    // One frame per draw (the first, which finds the clock stale, may take two).
    assert.ok(rafRequests <= draws.length + 2, `${rafRequests} rAF for ${draws.length} draws`);
    assert.ok(Math.abs(lights.sets - draws.length) <= 2, `${lights.sets} steps for ${draws.length} draws`);
    // Stepped in the wake-up timer's task, not inside the frame (which made Blink run one more frame).
    assert.ok(setsInFrame <= 1, `${setsInFrame} of ${lights.sets} steps inside a rAF callback`);
    assert.equal(frames.size + timers.size, 0);
  } finally {
    g.document = undefined;
  }
});

test("a clock that holds frames for the vsync keeps its wake-up lead after a stale clock unsubscribes", () => {
  vsync = 1000 / 60;
  const once = onHolidayFrame(() => undefined);
  runStale(500);
  once();
  const draws: number[] = [];
  rafRequests = 0;
  const stop = onHolidayFrame((t) => draws.push(t));
  run(2000);
  stop();
  const expected = 2000 / (Math.ceil((1000 / 30 - 1) / vsync - 1e-9) * vsync);
  assert.ok(draws.length >= expected - 2 && draws.length <= expected + 1, `${draws.length} draws`);
  assert.ok(rafRequests <= draws.length + 2, `${rafRequests} rAF for ${draws.length} draws`);
});

test("with snow and embers off the lights still step 30 times a second, and with nothing to step the clock sleeps", () => {
  vsync = 1000 / 120;
  const lights = {
    animationName: "holiday-twinkle",
    playState: "running",
    currentTime: 0 as number | null,
    effect: { getComputedTiming: () => ({ iterations: Number.POSITIVE_INFINITY }) },
    pause() {
      lights.playState = "paused";
    },
    play() {
      lights.playState = "running";
    },
  };
  let time = 0;
  let sets = 0;
  Object.defineProperty(lights, "currentTime", {
    get: () => time,
    set: (v: number) => {
      time = v;
      sets++;
    },
  });
  let all = [lights];
  let onStart: ((e: { animationName: string }) => void) | undefined;
  g.document = {
    getAnimations: () => all,
    addEventListener: (_: string, fn: typeof onStart) => (onStart = fn),
    removeEventListener: () => (onStart = undefined),
  };
  try {
    const stop = clockDecorations();
    run(1000);
    assert.ok(sets >= 28 && sets <= 31, `${sets} steps a second on a 120 Hz display`);
    // Reduced motion cancels it.
    lights.playState = "idle";
    all = [];
    run(2000);
    assert.equal(frames.size + timers.size, 0, "asleep");
    onStart?.({ animationName: "spin" });
    assert.equal(frames.size + timers.size, 0, "another animation does not wake it");
    all = [lights];
    lights.playState = "running";
    onStart?.({ animationName: "holiday-twinkle" });
    sets = 0;
    run(1000);
    assert.ok(sets >= 28 && sets <= 31, `${sets} steps after waking`);
    stop();
    assert.equal(lights.playState, "running", "handed back");
    assert.equal(frames.size + timers.size, 0);
    assert.equal(onStart, undefined);
  } finally {
    g.document = undefined;
    vsync = 1000 / 60;
  }
});
