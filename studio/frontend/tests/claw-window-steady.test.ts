// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The Claw window's opening thread read starts early and is taken once.

import assert from "node:assert/strict";
import test from "node:test";

import {
  THREAD_OPEN_MAX_AGE_MS,
  expectThreadOpen,
  setThreadOpenReader,
  takeThreadOpen,
} from "../src/lib/thread-open-prefetch.ts";

test("an expected thread is read once, by whichever side comes second, and taken once", async () => {
  const reads: string[] = [];
  setThreadOpenReader(null);
  expectThreadOpen("claw-thread");
  assert.equal(reads.length, 0);
  setThreadOpenReader((threadId) => {
    reads.push(threadId);
    return Promise.resolve({ threadId });
  });
  assert.deepEqual(reads, ["claw-thread"]);
  assert.equal(takeThreadOpen("another-thread"), null);
  const read = takeThreadOpen("claw-thread");
  assert.ok(read);
  assert.deepEqual(await read, { threadId: "claw-thread" });
  assert.equal(takeThreadOpen("claw-thread"), null);

  expectThreadOpen("second");
  assert.deepEqual(reads, ["claw-thread", "second"]);
  assert.ok(takeThreadOpen("second"));
  setThreadOpenReader(null);
});

test("a failed early read is left to the runtime, and an old one is not used", async () => {
  setThreadOpenReader(() => Promise.reject(new Error("offline")));
  expectThreadOpen("failing");
  const read = takeThreadOpen("failing");
  assert.ok(read);
  await assert.rejects(read);

  const realNow = performance.now.bind(performance);
  let shift = 0;
  Object.defineProperty(performance, "now", { configurable: true, value: () => realNow() + shift });
  try {
    setThreadOpenReader(() => Promise.resolve("rows"));
    expectThreadOpen("stale");
    shift = THREAD_OPEN_MAX_AGE_MS + 1;
    assert.equal(takeThreadOpen("stale"), null);
  } finally {
    Object.defineProperty(performance, "now", { configurable: true, value: realNow });
    setThreadOpenReader(null);
  }
});
