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
const { fireWindowEvent } = installLocalStorageFake();
const { currentWindows, watchSubscriptionUsage, windowLabel } = await import(
  "../src/features/token-limit/subscription-usage.ts"
);

test("usage is polled only while a subscription is connected", async (t) => {
  const timers = new Set<number>();
  Object.assign(window, {
    setInterval: () => timers.add(1) && 1,
    clearInterval: (id: number) => timers.delete(id),
  });
  const fetched = t.mock.method(globalThis, "fetch", async () =>
    Response.json({ windows: [] }),
  );

  watchSubscriptionUsage([])();
  assert.equal(fetched.mock.callCount(), 0);

  const stop = watchSubscriptionUsage(["one", "two"]);
  fireWindowEvent("focus", {});
  await setImmediate();
  assert.equal(fetched.mock.callCount(), 2);
  assert.equal(timers.size, 1);
  stop();
  assert.equal(timers.size, 0);
});

test("a window that already reset is hidden, the rest are named by length", () => {
  const windows = [99, 101, null].map((reset_at) => ({
    used_percent: 90,
    seconds: 18_000,
    reset_at,
  }));
  const [shown] = currentWindows([{ id: "a", name: "A", windows }], 100_000);
  assert.deepEqual(shown.windows, windows.slice(1));
  assert.deepEqual(
    [18_000, 604_800, null].map((seconds) =>
      windowLabel({ seconds }, String, "en"),
    ),
    ["5 hours", "scheduledTasks.form.weekly", "tokenLimit.title"],
  );
});
