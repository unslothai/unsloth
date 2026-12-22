// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  THREAD_OPEN_MAX_AGE_MS,
  expectThreadOpen,
  setThreadOpenReader,
  takeThreadOpen,
} from "../src/lib/thread-open-prefetch.ts";

test("an expected thread is read once, by whichever side comes second, and taken once", async (t) => {
  t.after(() => setThreadOpenReader(null));
  const reads: string[] = [];
  expectThreadOpen("first");
  setThreadOpenReader((threadId) => {
    reads.push(threadId);
    return threadId === "failing" ? Promise.reject(new Error("offline")) : Promise.resolve(threadId);
  });
  assert.equal(takeThreadOpen("another"), null);
  assert.equal(await takeThreadOpen("first"), "first");
  assert.equal(takeThreadOpen("first"), null);
  expectThreadOpen("second");
  assert.equal(await takeThreadOpen("second"), "second");
  expectThreadOpen("failing");
  await assert.rejects(takeThreadOpen("failing") ?? Promise.resolve());
  assert.deepEqual(reads, ["first", "second", "failing"]);

  expectThreadOpen("stale");
  const later = performance.now() + THREAD_OPEN_MAX_AGE_MS + 1;
  t.mock.method(performance, "now", () => later);
  assert.equal(takeThreadOpen("stale"), null);
});
