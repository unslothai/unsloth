// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

// A fake display: rAF callbacks run on the next vsync, timers at their due time.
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

const { onHolidayFrame } = await import(
  "../src/features/holiday/frame-clock.ts"
);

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
    // The every-frame loop drew on the first vsync at least 32.3 ms after the last draw.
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
    // Two subscribers share one wake-up per draw, far below one per vsync.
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
  // Past the 2 ms a 144 Hz calibration leaves, on 1 ms timestamps (a miss is exactly 50 ms).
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
