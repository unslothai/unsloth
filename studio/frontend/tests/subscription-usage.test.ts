// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
const realFetch = globalThis.fetch;
test.afterEach(() => {
  globalThis.fetch = realFetch;
});
const { fireWindowEvent } = installLocalStorageFake();
const {
  currentWindows,
  refreshSubscriptionUsage,
  watchSubscriptionUsage,
  windowLabel,
  windowPercent,
} = await import("../src/features/token-limit/subscription-usage.ts");

test("usage is polled only while a subscription is connected", async () => {
  const timers = new Map<number, () => void>();
  let id = 0;
  Object.assign(window, {
    setInterval(fn: () => void) {
      timers.set(++id, fn);
      return id;
    },
    clearInterval: (key: number) => timers.delete(key),
  });
  const asked: string[] = [];
  globalThis.fetch = async (input) => {
    asked.push(String(input));
    return Response.json({ windows: [] });
  };

  watchSubscriptionUsage([])();
  assert.deepEqual([asked.length, timers.size], [0, 0]);

  const stop = watchSubscriptionUsage(["one", "two"]);
  await setImmediate();
  assert.deepEqual(asked, [
    "/api/providers/one/codex/usage",
    "/api/providers/two/codex/usage",
  ]);
  fireWindowEvent("focus", {});
  await setImmediate();
  assert.equal(asked.length, 2, "a fresh reading is not asked for again");
  stop();
  assert.equal(timers.size, 0);
});

test("a failed reading does not throw", async () => {
  globalThis.fetch = async () => new Response("{}", { status: 502 });
  await refreshSubscriptionUsage(["down"]);
});

test("a window that already reset is not shown", () => {
  const at = (reset_at: number | null) => ({
    used_percent: 90,
    seconds: 18_000,
    reset_at,
  });
  const usage = [
    { id: "a", name: "A", windows: [at(99), at(101), at(null)] },
    { id: "b", name: "B", windows: [at(99)] },
  ];
  assert.deepEqual(currentWindows(usage, 100_000), [
    { id: "a", name: "A", windows: [at(101), at(null)] },
  ]);
});

test("windows are named by their length and never round up to full", () => {
  const label = (seconds: number | null) => windowLabel({ seconds }, String, "en");
  assert.deepEqual(
    [18_000, 604_800, 86_400, 5_400, null].map(label),
    [
      "5 hours",
      "scheduledTasks.form.weekly",
      "1 day",
      "90 minutes",
      "tokenLimit.title",
    ],
  );
  const percent = (used_percent: number) =>
    windowPercent({ used_percent, seconds: null, reset_at: null });
  assert.deepEqual([57, 99.9, 100].map(percent), [57, 99, 100]);
});
