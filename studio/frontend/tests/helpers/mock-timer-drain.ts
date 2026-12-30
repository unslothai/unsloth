// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Drain on timer counts plus a barrier; fixed rounds or row quiescence stop early.

import { mock, type TestContext } from "node:test";

type TimerHandle = ReturnType<typeof setTimeout>;
type SetTimeoutFn = typeof globalThis.setTimeout;
type ClearTimeoutFn = typeof globalThis.clearTimeout;

const TICK_MS = 1000;
const MICROTASK_TURNS = 6;
const QUIET_ROUNDS = 3;
const MAX_ROUNDS = 600;
const BARRIER_AFTER_TURN = 2;

const COUNTED = Symbol("unsloth.mockTimerDrain.counted");

interface TimerCounter {
  outstanding: number;
  activity: number;
  entries: Map<TimerHandle, { done: boolean; handle?: TimerHandle }>;
}

let counter: TimerCounter | null = null;

function countedSetTimeout(): (SetTimeoutFn & { [COUNTED]?: true }) | null {
  const current = globalThis.setTimeout as SetTimeoutFn & { [COUNTED]?: true };
  return current[COUNTED] === true ? current : null;
}

function inheritSymbols(from: object, to: object): void {
  for (const key of Object.getOwnPropertySymbols(from)) {
    const descriptor = Object.getOwnPropertyDescriptor(from, key);
    if (descriptor !== undefined) Object.defineProperty(to, key, descriptor);
  }
}

/** Use, not t.mock.timers.enable: the counter must wrap the mocked setTimeout. */
export function enableCountedTimers(t: TestContext): (ms: number) => void {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  if (countedSetTimeout() === null) {
    const mockedSetTimeout = globalThis.setTimeout as SetTimeoutFn;
    const mockedClearTimeout = globalThis.clearTimeout as ClearTimeoutFn;
    const state: TimerCounter = {
      outstanding: 0,
      activity: 0,
      entries: new Map(),
    };
    counter = state;

    const wrappedSetTimeout = ((
      callback: (...args: unknown[]) => void,
      ms?: number,
      ...args: unknown[]
    ) => {
      const entry: { done: boolean; handle?: TimerHandle } = { done: false };
      state.outstanding += 1;
      state.activity += 1;
      const run = (...callbackArgs: unknown[]): void => {
        if (!entry.done) {
          entry.done = true;
          state.outstanding -= 1;
          state.activity += 1;
          if (entry.handle !== undefined) state.entries.delete(entry.handle);
        }
        callback(...callbackArgs);
      };
      entry.handle = mockedSetTimeout(
        run as never,
        ms as never,
        ...(args as never[]),
      ) as TimerHandle;
      if (!entry.done) state.entries.set(entry.handle, entry);
      return entry.handle;
    }) as SetTimeoutFn & { [COUNTED]?: true };
    inheritSymbols(mockedSetTimeout, wrappedSetTimeout);
    wrappedSetTimeout[COUNTED] = true;

    const wrappedClearTimeout = ((handle?: TimerHandle) => {
      if (handle !== undefined) {
        const entry = state.entries.get(handle);
        if (entry !== undefined && !entry.done) {
          entry.done = true;
          state.outstanding -= 1;
          state.activity += 1;
        }
        state.entries.delete(handle);
      }
      return mockedClearTimeout(handle as never);
    }) as ClearTimeoutFn;
    inheritSymbols(mockedClearTimeout, wrappedClearTimeout);

    globalThis.setTimeout = wrappedSetTimeout;
    globalThis.clearTimeout = wrappedClearTimeout;
  }
  return (ms: number) => t.mock.timers.tick(ms);
}

export type Barrier = () => Promise<unknown>;

export function countedTimersInstalled(): boolean {
  return countedSetTimeout() !== null;
}

export function pendingTimerCount(): number {
  return countedSetTimeout() === null || counter === null
    ? 0
    : counter.outstanding;
}

export interface DrainOptions {
  barrier?: Barrier;
  until?: () => boolean;
  label?: string;
  maxRounds?: number;
}

export async function drainMockedTimers(
  tick: (ms: number) => void,
  options: DrainOptions = {},
): Promise<void> {
  const { until, barrier, label = "drain", maxRounds = MAX_ROUNDS } = options;
  const state = counter;
  if (countedSetTimeout() === null || state === null) {
    throw new Error(
      `${label}: the timer counter is not installed, so there is nothing to drain ON. ` +
        "Enable the mocked clock with enableCountedTimers(t) rather than " +
        "t.mock.timers.enable, and do it before the code under test schedules anything.",
    );
  }
  let quiet = 0;
  for (let round = 0; round < maxRounds; round += 1) {
    const activityBefore = state.activity;
    tick(TICK_MS);
    for (let turn = 0; turn < MICROTASK_TURNS; turn += 1) {
      await new Promise((resolve) => setImmediate(resolve));
      if (turn === BARRIER_AFTER_TURN && barrier !== undefined) await barrier();
    }
    quiet =
      state.outstanding === 0 && state.activity === activityBefore
        ? quiet + 1
        : 0;
    if (quiet >= QUIET_ROUNDS && (until === undefined || until())) return;
  }
  const pending = state.outstanding;
  if (pending > 0 || quiet < QUIET_ROUNDS) {
    throw new Error(
      `${label}: drain exhausted after ${maxRounds} rounds, ` +
        (pending > 0
          ? `with ${pending} timer(s) still pending`
          : `with no timer pending but work still scheduling or firing within the ` +
            `last ${QUIET_ROUNDS} rounds`) +
        ". Nothing read after this point is trustworthy: a queued write has not landed, " +
        "so the store still shows the PREVIOUS value, which reads as a wrong value " +
        "rather than a missing one. Fix the work or raise the backstop; do not read this " +
        "as the store losing an edit.",
    );
  }
  throw new Error(
    `${label}: drain exhausted after ${maxRounds} rounds. The timers all settled, but ` +
      "the caller's condition never held, so the work either never ran or is not the " +
      "work this was waiting for. This is not the assertion below failing on a wrong value.",
  );
}

const ELAPSE_STEP_MS = 50;
/** Real time: the mocked clock runs far ahead during an import. */
const MOCKED_CLOCK_REAL_LIMIT_MS = 60_000;

export function mockElapsedTime(barrier?: Barrier): (ms: number) => Promise<void> {
  mock.timers.enable({ apis: ["setTimeout"] });
  return async (ms) => {
    for (let left = ms; left > 0; left -= ELAPSE_STEP_MS) {
      mock.timers.tick(Math.min(ELAPSE_STEP_MS, left));
      for (let turn = 0; turn < MICROTASK_TURNS; turn += 1) {
        await new Promise((resolve) => setImmediate(resolve));
        if (turn === BARRIER_AFTER_TURN && barrier !== undefined) await barrier();
      }
    }
  };
}

export async function onMockedClock<T>(
  t: TestContext,
  work: () => Promise<T>,
): Promise<{ result: T; elapsedMs: number }> {
  const started = Date.now();
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: started });
  let running = true;
  const finished = work().finally(() => {
    running = false;
  });
  finished.catch(() => undefined);
  const giveUpAt = performance.now() + MOCKED_CLOCK_REAL_LIMIT_MS;
  while (running) {
    // The loop keeps the process alive, so endless work would hang the run.
    if (performance.now() > giveUpAt) {
      throw new Error(`the work had not ended after ${Date.now() - started} ms on the mocked clock`);
    }
    t.mock.timers.tick(10);
    await new Promise((resolve) => setImmediate(resolve));
  }
  const result = await finished;
  return { result, elapsedMs: Date.now() - started };
}
