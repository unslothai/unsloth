// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import type * as Store from "../src/features/benchmarks/stores/benchmarks-store.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("logging out stops a run first, and its lease goes after a renewal still on its way", async () => {
  const order: string[] = [];
  let renew = () => {};
  globalThis.window = Object.assign(new EventTarget(), {
    setInterval: (fn: () => void) => {
      renew = fn;
      return 1;
    },
    clearInterval() {},
  }) as unknown as Window & typeof globalThis;
  let answer = () => {};
  let takes = 0;
  let finish = () => {};
  let running: AbortSignal | undefined;
  const signOut = () => window.dispatchEvent(new Event("session-ending", { cancelable: true }));
  const { useBenchmarksStore } = loadWithStubs<typeof Store>(
    new URL("../src/features/benchmarks/stores/benchmarks-store.ts", import.meta.url),
    {
      zustand: await import("zustand"),
      "zustand/middleware": { persist: (create: unknown) => create },
      "@/features/benchmark/stores/benchmark-runtime-store": {
        useBenchmarkRuntimeStore: { getState: () => ({ isRunning: false, backendActive: false }) },
      },
      "@/features/auth": { AUTH_SESSION_ENDING_EVENT: "session-ending" },
      "@/lib/toast": { toast: { info() {} } },
      "../api/apply-to-chat": {},
      "../api/bench-runner": {
        BenchSetupError: Error,
        runBenchmark: (_config: unknown, _events: unknown, signal: AbortSignal) =>
          new Promise((_, reject) => {
            running = signal;
            finish = () => reject(new Error("stopped"));
          }),
      },
      "../api/bench-runs-api": {
        BenchLeaseHeldError: class extends Error {},
        takeBenchLease: async () => {
          if (++takes === 1) return 0;
          await new Promise<void>((resolve) => {
            answer = resolve;
          });
          order.push("renewed");
          return 0;
        },
        releaseBenchLease: async () => void order.push("released"),
      },
      "../lib/bench-math": math,
    },
  );
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  const run = useBenchmarksStore.getState().start();
  await settle();
  renew();
  // Logging out waits for the restore, which needs the session.
  assert.equal(signOut(), false);
  assert.equal(running?.aborted, true);
  finish();
  await run;
  assert.equal(signOut(), true);
  await settle();
  assert.deepEqual(order, []);
  answer();
  await settle();
  assert.deepEqual(order, ["renewed", "released"]);
});
