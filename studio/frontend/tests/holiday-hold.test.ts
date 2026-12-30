// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

const g = globalThis as Record<string, unknown>;
let now = 1000;
let nextId = 1;
const frames = new Map<number, (t: number) => void>();
const timers = new Map<number, { due: number; fn: () => void }>();
g.performance = { now: () => now };
g.requestAnimationFrame = (fn: (t: number) => void) => {
  frames.set(nextId, fn);
  return nextId++;
};
g.cancelAnimationFrame = (id: number) => frames.delete(id);
g.setTimeout = (fn: () => void, ms = 0) => {
  timers.set(nextId, { due: now + ms, fn });
  return nextId++;
};
g.clearTimeout = (id: number | undefined) =>
  id !== undefined && timers.delete(id);

class FakeAnimation {
  playState = "running";
  effect = {
    getComputedTiming: () => ({ iterations: Number.POSITIVE_INFINITY }),
  };
  currentTime = 0;
  animationName: string;
  constructor(animationName: string) {
    this.animationName = animationName;
  }
  pause() {
    this.playState = "paused";
  }
  play() {
    this.playState = "running";
  }
}
let animations: FakeAnimation[] = [];
const started = new Set<(e: { animationName: string }) => void>();
g.document = {
  getAnimations: () => animations,
  addEventListener: (_: string, fn: () => void) => started.add(fn),
  removeEventListener: (_: string, fn: () => void) => started.delete(fn),
};

function run(ms: number): void {
  for (const end = now + ms; now < end; now += 1) {
    for (const [id, t] of [...timers]) {
      if (t.due <= now) {
        timers.delete(id);
        t.fn();
      }
    }
    if (now % 16 === 0) {
      const due = [...frames];
      frames.clear();
      for (const [, fn] of due) {
        fn(now);
      }
    }
  }
}

const { holdHoliday, holidayHeld, holidayTime, onHolidayHold } = await import(
  "../src/features/holiday/hold.ts"
);
const { onHolidayFrame } = await import(
  "../src/features/holiday/frame-clock.ts"
);

beforeEach(() => {
  holdHoliday(false);
  animations = [];
});

test("decoration time stops while held and goes on from there", () => {
  const before = holidayTime();
  now += 50;
  assert.equal(holidayTime(), before + 50);
  holdHoliday(true);
  now += 5000;
  assert.equal(holidayTime(), before + 50);
  holdHoliday(false);
  assert.equal(holidayTime(), before + 50);
  now += 20;
  assert.equal(holidayTime(), before + 70);
});

test("saying the same thing twice changes nothing", () => {
  const heard: boolean[] = [];
  const stop = onHolidayHold((held) => heard.push(held));
  holdHoliday(false);
  holdHoliday(true);
  now += 100;
  holdHoliday(true);
  now += 100;
  holdHoliday(false);
  holdHoliday(false);
  stop();
  holdHoliday(true);
  assert.deepEqual(heard, [true, false]);
  assert.equal(holidayHeld(), true);
});

test("a held clock draws nothing, wakes nothing, and goes on without a jump", () => {
  const drawn: number[] = [];
  const stop = onHolidayFrame((t) => drawn.push(t));
  run(1000);
  const count = drawn.length;
  assert.ok(count >= 15, `${count} draws in a second`);
  holdHoliday(true);
  run(60_000);
  assert.equal(drawn.length, count);
  assert.equal(timers.size + frames.size, 0);
  holdHoliday(false);
  run(1000);
  assert.ok(drawn.length >= count + 15);
  const steps = drawn.slice(1).map((t, i) => t - drawn[i]);
  assert.ok(
    steps.every((s) => s > 0 && s < 80),
    `steps ${Math.min(...steps)} to ${Math.max(...steps)} ms`,
  );
  stop();
  assert.equal(timers.size + frames.size, 0);
});

test("a canvas that starts while held waits for the release", () => {
  holdHoliday(true);
  let draws = 0;
  const stop = onHolidayFrame(() => draws++);
  run(500);
  assert.equal(draws, 0);
  holdHoliday(false);
  run(200);
  assert.ok(draws > 0);
  stop();
});

test("only the endless decorations are paused, and one cancelled meanwhile stays cancelled", () => {
  const glow = new FakeAnimation("holiday-twinkle");
  const edge = new FakeAnimation("deco-twinkle");
  const spinner = new FakeAnimation("spin");
  animations = [glow, edge, spinner];
  holdHoliday(true);
  assert.deepEqual(
    animations.map((a) => a.playState),
    ["paused", "paused", "running"],
  );
  edge.playState = "idle";
  holdHoliday(false);
  assert.deepEqual(
    animations.map((a) => a.playState),
    ["running", "idle", "running"],
  );
});

test("a decoration that starts while held waits for the release too", () => {
  holdHoliday(true);
  const late = new FakeAnimation("holiday-twinkle");
  const spinner = new FakeAnimation("spin");
  animations = [late, spinner];
  for (const { animationName } of animations) {
    for (const fn of [...started]) {
      fn({ animationName });
    }
  }
  assert.deepEqual([late.playState, spinner.playState], ["paused", "running"]);
  holdHoliday(false);
  assert.equal(late.playState, "running");
  assert.equal(started.size, 0);
});
