// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import type * as Store from "../src/features/benchmark/stores/benchmark-runtime-store.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

async function setup(api: Record<string, unknown>) {
  const { useBenchmarkRuntimeStore } = loadWithStubs<typeof Store>(
    new URL("../src/features/benchmark/stores/benchmark-runtime-store.ts", import.meta.url),
    {
      zustand: await import("zustand"),
      "../api/benchmark-api": { isRecoverableTransportError: () => false, ...api },
      "../lib/log-entry": {},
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

test("Stop pressed before the run was sent keeps it from being sent", async () => {
  const answers: ((status: object) => void)[] = [];
  let sent = 0;
  const store = await setup({
    getBenchmarkStatus: () => new Promise((r) => answers.push(r)),
    runBenchmark: async () => (sent++, { success: true }),
    cancelBenchmark: async () => ({ success: true, details: { cancelled: false } }),
  });
  const run = store.getState().run("m.gguf");
  await until(() => answers.length > 0);
  const stop = store.getState().requestCancel();
  answers[0]({ last_op_seq: 0 });
  await Promise.all([run, stop]);
  assert.equal(sent, 0);
  assert.equal(store.getState().phase, "canceled");
});

test("Stop is asked for again when it reached the server before the run", { timeout: 5000 }, async () => {
  let end: ((response: object) => void) | null = null;
  let stops = 0;
  const store = await setup({
    getBenchmarkStatus: async () => ({ last_op_seq: 0 }),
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
    getBenchmarkStatus: async () => ({ last_op_seq: 0 }),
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

test("a run whose answer was lost never takes another run's result", { timeout: 15000 }, async () => {
  const active = (last_op_seq: number) => ({ is_benchmark_active: true, last_op_seq });
  const ended = (last_op_seq: number, last_op_status: string) => ({
    is_benchmark_active: false,
    last_op_seq,
    last_op_status,
  });
  // The first status is the one read before the run is sent.
  const outcome = async (...statuses: object[]) => {
    const store = await setup({
      isRecoverableTransportError: () => true,
      getBenchmarkStatus: async () => (statuses.length > 1 ? statuses.shift() : statuses[0]),
      runBenchmark: async () => {
        throw new Error("connection lost");
      },
    });
    await store.getState().run("m.gguf");
    const { phase, error } = store.getState();
    return error?.startsWith("Lost track of this run") ? "lost" : phase;
  };
  assert.deepEqual(
    await Promise.all([
      outcome(ended(4, "error"), active(5), ended(5, "success")),
      outcome(ended(4, "error"), ended(5, "success")),
      // Another tab's run, seen running, then seen only once it ended.
      outcome(ended(4, "success"), active(6), ended(6, "success")),
      outcome(ended(4, "success"), active(5), ended(6, "success")),
    ]),
    ["success", "success", "lost", "lost"],
  );
});
