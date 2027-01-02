// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import { setImmediate } from "node:timers/promises";

import { RETRY_MS, repeatLoad } from "../src/features/monitor/repeat-load.ts";
import { readSrc } from "./helpers/kit.ts";

const REPEAT_MS = 60_000;

function setup(
  t: TestContext,
  options: { once?: boolean; repeatMs?: number | null } = {},
) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const state = { hidden: false, fail: false, asked: 0, got: [] as number[] };
  const pending: (() => void)[] = [];
  const held = { on: false };
  const loader = repeatLoad<number>({
    fetch: async () => {
      state.asked += 1;
      const mine = state.asked;
      if (held.on) {
        await new Promise<void>((resolve) => pending.push(resolve));
      }
      if (state.fail) {
        throw new Error("offline");
      }
      return mine;
    },
    onLoaded: (value) => state.got.push(value),
    repeatMs: options.repeatMs === undefined ? REPEAT_MS : options.repeatMs,
    once: options.once ?? false,
    hidden: () => state.hidden,
  });
  const pass = async (ms: number) => {
    t.mock.timers.tick(ms);
    await setImmediate();
  };
  return { ...loader, state, pending, held, pass };
}

test("history repeats on its interval and no sooner", async (t) => {
  const run = setup(t);
  run.load();
  await run.pass(0);
  await run.pass(REPEAT_MS - 1);
  assert.equal(run.state.asked, 1);
  await run.pass(1);
  assert.equal(run.state.asked, 2);
});

test("a failed load is tried again soon, also for a window that does not repeat", async (t) => {
  const run = setup(t, { repeatMs: null });
  run.state.fail = true;
  run.load();
  await run.pass(0);
  run.state.fail = false;
  await run.pass(RETRY_MS);
  assert.deepEqual(run.state.got, [2]);
  await run.pass(REPEAT_MS * 5);
  assert.equal(run.state.asked, 2);
});

test("a range picked while paused loads once and then holds still", async (t) => {
  const run = setup(t, { once: true });
  run.load();
  await run.pass(0);
  await run.pass(REPEAT_MS * 3);
  run.load();
  await run.pass(0);
  assert.deepEqual([run.state.asked, run.state.got], [1, [1]]);
});

test("nothing loads while hidden", async (t) => {
  const run = setup(t);
  run.state.hidden = true;
  run.load();
  await run.pass(REPEAT_MS * 2);
  assert.equal(run.state.asked, 0);
  run.state.hidden = false;
  run.load();
  await run.pass(0);
  assert.equal(run.state.asked, 1);
});

test("after stopping, a late answer is dropped and no timer is left", async (t) => {
  const run = setup(t);
  run.held.on = true;
  run.load();
  run.stop();
  for (const answer of run.pending) {
    answer();
  }
  await run.pass(REPEAT_MS * 2);
  assert.deepEqual([run.state.asked, run.state.got], [1, []]);
});

test("overlapping loads keep the newest answer and one timer", async (t) => {
  const run = setup(t);
  run.held.on = true;
  run.load();
  run.load();
  run.held.on = false;
  for (const answer of run.pending.reverse()) {
    answer();
    await setImmediate();
  }
  assert.deepEqual(run.state.got, [2]);
  await run.pass(REPEAT_MS);
  assert.equal(run.state.asked, 3);
});

test("a panel nobody can see counts as hidden, not paused", () => {
  assert.match(
    readSrc("features/monitor/monitor-panel.tsx"),
    /useMonitorCards\(\s*"overview",\s*paused,\s*!active \|\| !onScreen,/,
  );
});
