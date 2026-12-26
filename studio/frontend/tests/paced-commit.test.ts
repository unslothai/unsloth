// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";

import { createPacedCommit, LIVE_COST_MS, REST_MS } from "../src/hooks/use-paced-commit.ts";
import { stubFrames } from "./helpers/paced-frames.ts";

const CHEAP = LIVE_COST_MS;
const SLOW = LIVE_COST_MS + 1;

function start(t: TestContext) {
  const frames = stubFrames(t);
  const paced = createPacedCommit();
  const seen: number[] = [];
  return { ...frames, seen, end: paced.end, move: (value: number) => paced.next(() => seen.push(value)) };
}

test("a cheap page follows the drag, once per frame and with the newest value", (t) => {
  const { seen, move, paint, wait, end } = start(t);
  move(1);
  assert.deepEqual(seen, [1], "the first move shows at once");
  move(2);
  move(3);
  assert.deepEqual(seen, [1]);
  paint(CHEAP);
  assert.deepEqual(seen, [1, 3]);
  paint(CHEAP);
  assert.deepEqual(seen, [1, 3], "a held pointer commits nothing");
  move(4);
  assert.deepEqual(seen, [1, 3, 4]);
  end();
  paint(CHEAP);
  wait(1000);
  assert.deepEqual(seen, [1, 3, 4]);
});

test("a slow page waits for a pause after two slow frames", (t) => {
  const { seen, move, paint, wait, end } = start(t);
  move(1);
  move(2);
  paint(SLOW);
  assert.deepEqual(seen, [1, 2], "the first step alone does not decide");
  move(3);
  paint(SLOW);
  for (const value of [4, 5, 6]) {
    move(value);
    wait(REST_MS - 1);
  }
  assert.deepEqual(seen, [1, 2], "every move restyled the whole page");
  wait(1);
  assert.deepEqual(seen, [1, 2, 6]);
  move(7);
  end();
  assert.deepEqual(seen, [1, 2, 6, 7]);
  wait(1000);
  assert.deepEqual(seen, [1, 2, 6, 7]);
});

test("one busy frame keeps the preview live, and a page that is cheap again gets it back", (t) => {
  const { seen, move, paint, wait } = start(t);
  move(1);
  paint(CHEAP);
  move(2);
  paint(SLOW);
  move(3);
  assert.deepEqual(seen, [1, 2, 3]);
  paint(SLOW);
  move(4);
  assert.deepEqual(seen, [1, 2, 3]);
  wait(REST_MS);
  assert.deepEqual(seen, [1, 2, 3, 4]);
  paint(CHEAP);
  move(5);
  assert.deepEqual(seen, [1, 2, 3, 4, 5]);
});

test("a hidden tab draws no frames and still gets the last value", (t) => {
  const { seen, move, wait, end } = start(t);
  move(1);
  move(2);
  wait(REST_MS);
  assert.deepEqual(seen, [1, 2]);
  move(3);
  end();
  assert.deepEqual(seen, [1, 2, 3]);
});

test("the next drag measures anew, also when the last frame of the one before is late", (t) => {
  const { seen, move, paint, end } = start(t);
  move(1);
  paint(SLOW);
  move(2);
  paint(SLOW);
  move(3);
  end();
  assert.deepEqual(seen, [1, 2, 3]);
  move(4);
  end();
  move(5);
  move(6);
  assert.deepEqual(seen, [1, 2, 3, 4, 5]);
  paint(CHEAP);
  assert.deepEqual(seen, [1, 2, 3, 4, 5, 6]);
});
