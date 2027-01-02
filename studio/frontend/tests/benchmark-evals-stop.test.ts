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
  const fullOutcome = async (...statuses: object[]) => {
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
    return error ?? phase;
  };
  const outcome = async (...statuses: object[]) => {
    return (await fullOutcome(...statuses)).split(/[.] /)[0];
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
  // A successor may already have replaced our terminal status before the first poll.
  assert.match(await fullOutcome(active("theirs"), ended("theirs", "success")), /history/);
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

for (const seenEnd of [true, false]) {
  test(`Stop is available on a new observed eval (terminal poll=${seenEnd})`, async () => {
    const store = await setup({
      cancelBenchmark: async () => ({ success: true, details: { cancelled: true } }),
    });
    const { applyBackendStatus, requestCancel } = store.getState();
    const first = { is_benchmark_active: true, can_cancel: true, run_token: "first" };
    applyBackendStatus(first);
    await requestCancel();
    applyBackendStatus(first);
    assert.equal(store.getState().cancelRequested, true);
    if (seenEnd) {
      applyBackendStatus({ ...first, is_benchmark_active: false, last_op_status: "cancelled" });
      assert.equal(store.getState().phase, "canceled");
    }
    applyBackendStatus({ ...first, run_token: "next" });
    assert.equal(store.getState().isRunning, true);
    assert.equal(store.getState().canCancel, true);
    assert.equal(store.getState().cancelRequested, false);
  });
}

test("only the initiating tab has the run's checkpoint for the card", { timeout: 5000 }, async () => {
  let finish!: (response: object) => void;
  const store = await setup({
    runBenchmark: () => new Promise((resolve) => { finish = resolve; }),
  });
  const run = store.getState().run("A:Q4");
  await until(() => store.getState().isRunning);
  assert.equal(store.getState().model, "A:Q4");
  assert.equal(store.getState().task, "mmlu");
  finish({ success: true });
  await run;
  store.getState().applyBackendStatus({ is_benchmark_active: true, run_token: "another" });
  assert.equal(store.getState().model, null);
  assert.equal(store.getState().task, null);
});

test("a late active poll cannot resurrect a run after a newer terminal poll", async (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const store = await setup({});
  const active = { is_benchmark_active: true, run_token: "observed" };
  store.getState().applyBackendStatus(active);
  let release!: () => void;
  let calls = 0;
  let close!: () => void;
  type Stream = typeof import("../src/features/benchmark/api/benchmark-api.ts").streamBenchmarkLogs;
  const streams: Parameters<Stream>[0][] = [];
  const messages: string[] = [];
  store.setState({ appendLog: (entry) => { messages.push(entry.line); } });
  const previous = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", { value: new EventTarget(), configurable: true });
  t.after(() => {
    close?.();
    if (previous) Object.defineProperty(globalThis, "window", previous);
    else Reflect.deleteProperty(globalThis, "window");
  });
  const { useBenchmarkRuntimeLifecycle } = loadWithStubs<
    typeof import("../src/features/benchmark/hooks/use-benchmark-runtime-lifecycle.ts")
  >(new URL("../src/features/benchmark/hooks/use-benchmark-runtime-lifecycle.ts", import.meta.url), {
    react: { useEffect: (effect: () => () => void) => { close = effect(); } },
    "@/features/auth": { AUTH_SESSION_ENDING_EVENT: "end" },
    "@/features/benchmarks/lib/benchmark-account": { benchmarkAccountActive: () => true },
    "@/lib/toast": {},
    "../stores/benchmark-runtime-store": { useBenchmarkRuntimeStore: store },
    "../api/benchmark-api": {
      streamBenchmarkLogs: (options: Parameters<Stream>[0]) => {
        streams.push(options);
        return new Promise(() => {});
      },
      getBenchmarkStatus: async () => {
        if (++calls === 2) return { ...active, is_benchmark_active: false, last_op_status: "success" };
        await new Promise<void>((done) => { release = done; });
        return active;
      },
    },
  });
  useBenchmarkRuntimeLifecycle();
  t.mock.timers.tick(5000);
  await new Promise((r) => setImmediate(r));
  assert.equal(store.getState().phase, "success");
  release();
  await new Promise((r) => setImmediate(r));
  assert.equal(store.getState().phase, "success");
  assert.equal(store.getState().isRunning, false);
  store.getState().applyBackendStatus({ ...active, run_token: "new" });
  assert.equal(streams.length, 2);
  assert.equal(streams[0].signal.aborted, true);
  for (const [i, stream] of streams.entries()) {
    stream.onEvent({ event: "log", id: i, entry: { stream: "stdout", line: String(i), ts: null } });
  }
  assert.deepEqual(messages, ["1"]);
});

test("Stop targets the submitted or observed eval even when another starts before delivery", async () => {
  const tokens: string[] = [];
  let finish!: (response: object) => void;
  const store = await setup({
    runBenchmark: () => new Promise((resolve) => { finish = resolve; }),
    cancelBenchmark: async (token: string) => {
      tokens.push(token);
      return { success: true, details: { cancelled: true } };
    },
  });
  const run = store.getState().run("m.gguf");
  await until(() => !!finish);
  await store.getState().requestCancel();
  finish({ success: false, details: { cancelled: true } });
  await run;
  store.getState().applyBackendStatus({ is_benchmark_active: true, run_token: "peer" });
  await store.getState().requestCancel();
  assert.deepEqual(tokens, ["ours", "peer"]);
});

test("an observed eval does not inherit another run's failure, progress or log", async () => {
  const store = await setup({});
  const { applyBackendStatus } = store.getState();
  applyBackendStatus({ is_benchmark_active: true, run_token: "first" });
  store.setState({
    stage: "Scoring", progressPercent: 88,
    logLines: [{ stream: "stdout", line: "first" }] as never,
  });
  applyBackendStatus({ is_benchmark_active: false, last_op_status: "error", last_op_error: "Failed" });
  applyBackendStatus({ is_benchmark_active: true, run_token: "next" });
  const current = store.getState();
  assert.deepEqual([current.stage, current.progressPercent, current.logLines], [null, 0, []]);
  applyBackendStatus({ is_benchmark_active: false, last_op_status: "success", run_token: "next" });
  assert.equal(store.getState().phase, "success");
  assert.equal(store.getState().error, null);
});

test("a delayed Stop response cannot clear the pending Stop on the next run", async () => {
  let release!: () => void;
  const store = await setup({
    cancelBenchmark: async (token: string) => {
      if (token === "first") await new Promise<void>((resolve) => { release = resolve; });
      return { success: true, details: { cancelled: token === "next" } };
    },
  });
  const { applyBackendStatus, requestCancel } = store.getState();
  applyBackendStatus({ is_benchmark_active: true, run_token: "first" });
  const late = requestCancel();
  applyBackendStatus({ is_benchmark_active: true, run_token: "next" });
  await requestCancel();
  release();
  await late;
  assert.equal(store.getState().cancelRequested, true);
});
