// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import type * as Store from "../src/features/benchmark/stores/benchmark-runtime-store.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

async function setup(api: Record<string, unknown>, active = () => true) {
  const { useBenchmarkRuntimeStore } = loadWithStubs<typeof Store>(
    new URL("../src/features/benchmark/stores/benchmark-runtime-store.ts", import.meta.url),
    {
      zustand: await import("zustand"),
      "@/features/benchmarks/lib/benchmark-account": { benchmarkAccountActive: active },
      "../api/benchmark-api": { isRecoverableTransportError: () => false, ...api },
      "../lib/log-entry": {},
      "@/lib/navigation-nonce": { createNavigationNonce: () => "ours" },
      "@/features/benchmarks/stores/benchmarks-store": {
        useBenchmarksStore: { getState: () => ({ live: null }) },
      },
    },
  );
  return useBenchmarkRuntimeStore;
}
const until = async (done: () => boolean) => {
  while (!done()) await new Promise((r) => setTimeout(r, 5));
};

test("Stop is asked for again when it reached the server before the run", { timeout: 5000 }, async () => {
  let end: ((response: object) => void) | null = null;
  let stops = 0;
  const store = await setup({
    runBenchmark: () => new Promise((r) => (end = r)),
    cancelBenchmark: async () => {
      const cancelled = ++stops === 2;
      if (cancelled) end?.({ success: false, details: { cancelled } });
      return { success: true, details: { cancelled } };
    },
  });
  const run = store.getState().run("m.gguf");
  await until(() => end !== null);
  await Promise.all([run, store.getState().requestCancel()]);
  assert.equal(stops, 2);
  assert.equal(store.getState().phase, "canceled");
});

test("signing out stops this tab's run first, then clears its log", async () => {
  let end: ((response: object) => void) | null = null;
  const store = await setup({
    runBenchmark: () => new Promise((r) => (end = r)),
    cancelBenchmark: async () => {
      end?.({ success: false, details: { cancelled: true } });
      return { success: true, details: { cancelled: true } };
    },
  });
  const run = store.getState().run("m.gguf");
  await until(() => end !== null);
  store.setState({ logLines: [{ stream: "stdout", line: "private" }] as never });
  assert.equal(store.getState().endSession(), true);
  await run;
  assert.equal(store.getState().phase, "canceled");
  assert.equal(store.getState().endSession(), false);
  assert.deepEqual(
    [store.getState().phase, store.getState().logLines],
    ["idle", []],
  );
  // A run this tab doesn't own never holds up signing out.
  store.setState({ isRunning: true, ownsRun: false, phase: "running" });
  assert.equal(store.getState().endSession(), false);
  assert.equal(store.getState().phase, "idle");
});

test("a run whose answer was lost never takes another run's result", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  const active = (run_token: string | null) => ({ is_benchmark_active: true, run_token });
  const ended = (run_token: string | null, last_op_status: string) => ({
    is_benchmark_active: false,
    run_token,
    last_op_status,
  });
  const outcome = async (...statuses: object[]) => {
    let sent: { run_token?: string } = {};
    const store = await setup({
      isRecoverableTransportError: () => true,
      getBenchmarkStatus: async () => (statuses.length > 1 ? statuses.shift() : statuses[0]),
      runBenchmark: async (params: object) => {
        sent = params;
        throw new Error("connection lost");
      },
    });
    let done = false;
    const run = store.getState().run("m.gguf").finally(() => (done = true));
    while (!done) {
      await new Promise((r) => setImmediate(r));
      t.mock.timers.tick(1500);
    }
    await run;
    assert.equal(sent.run_token, "ours");
    const { phase, error } = store.getState();
    return error ? error.split(/[.] | before/)[0] : phase;
  };
  const LOST = "Lost track of this run";
  assert.equal(await outcome(active("ours"), ended("ours", "success")), "success");
  assert.equal(await outcome(ended("ours", "cancelled")), "canceled");
  // Replaced by another tab's run, seen running or only once it ended.
  assert.equal(await outcome(active("ours"), active("theirs"), ended("theirs", "success")), LOST);
  assert.equal(await outcome(active("ours"), ended("theirs", "success")), LOST);
  // Refused because another tab, or another account, started first, with the refusal lost too.
  assert.equal(await outcome(active("theirs")), LOST);
  assert.equal(await outcome(active(null)), LOST);
  // Never reached the server: the last run's result isn't this one's.
  assert.equal(await outcome(ended("theirs", "success")), "The benchmark request failed");
});

test("Stop isn't offered for another account's run, and comes back when one isn't granted", async () => {
  const store = await setup({
    cancelBenchmark: async () => ({ success: true, details: { cancelled: false } }),
  });
  const { applyBackendStatus } = store.getState();
  applyBackendStatus({ is_benchmark_active: true, can_cancel: false });
  assert.deepEqual([store.getState().isRunning, store.getState().canCancel], [true, false]);
  applyBackendStatus({ is_benchmark_active: true, can_cancel: true });
  assert.equal(store.getState().canCancel, true);
  const stop = store.getState().requestCancel();
  assert.equal(store.getState().cancelRequested, true);
  await stop;
  assert.equal(store.getState().cancelRequested, false);
});

test("a switch while loading the sweep store prevents the eval from starting", async () => {
  let active = true;
  let starts = 0;
  const store = await setup({
    runBenchmark: async () => { starts++; return { success: true }; },
  }, () => active);
  const run = store.getState().run("a.gguf");
  active = false;
  await run;
  assert.equal(starts, 0);
  assert.equal(store.getState().phase, "idle");
});

test("a switch drops a pending result and ends Stop retries", { timeout: 5000 }, async () => {
  let active = true;
  let stops = 0;
  let finish: (() => void) | undefined;
  const store = await setup({
    runBenchmark: () => new Promise((resolve) => {
      finish = () => resolve({ success: true });
    }),
    cancelBenchmark: async () => {
      stops++;
      active = false;
      return { success: true, details: { cancelled: false } };
    },
  }, () => active);
  const run = store.getState().run("a.gguf");
  await until(() => !!finish);
  await store.getState().requestCancel();
  assert.equal(stops, 1);
  finish?.();
  await run;
  assert.equal(store.getState().result, null);
  assert.equal(store.getState().endSession(), false);
  assert.equal(store.getState().phase, "idle");
});

for (const ownsRun of [true, false]) {
  test(`Evals Stop recovers from one 503 while polling stays active (ownsRun=${ownsRun})`,
    { timeout: 5000 }, async () => {
      let attempts = 0;
      const api = loadWithStubs<typeof import("../src/features/benchmark/api/benchmark-api.ts")>(
        new URL("../src/features/benchmark/api/benchmark-api.ts", import.meta.url),
        {
          "@/features/benchmarks/lib/benchmark-account": {
            requireBenchmarkAccount() {},
            benchmarkFetch: async (url: string, init: RequestInit) => {
              assert.equal(url, "/api/benchmarks/evals/cancel");
              assert.equal(init.method, "POST");
              if (++attempts === 1) return new Response("Unavailable", { status: 503 });
              return Response.json({ success: true, details: { cancelled: true } });
            },
          },
          "@/lib/format-fastapi-error": { readFastApiError: (res: Response) => res.text() },
          "@/lib/native-files": {}, "@/lib/sse-parser": {},
        },
      );
      const store = await setup({ cancelBenchmark: api.cancelBenchmark });
      store.setState({ ownsRun, isRunning: true, phase: "running" });
      const { applyBackendStatus, requestCancel } = store.getState();
      const first = requestCancel();
      await new Promise((resolve) => setImmediate(resolve));
      assert.equal(attempts, 1);
      applyBackendStatus({ is_benchmark_active: true, can_cancel: true });
      await first;
      assert.equal(store.getState().isRunning, true);
      if (!ownsRun) {
        assert.equal(store.getState().canCancel, true);
        assert.equal(store.getState().cancelRequested, false);
        await requestCancel();
      }
      assert.equal(attempts, 2);
      assert.equal(store.getState().cancelRequested, true);
    });
}
