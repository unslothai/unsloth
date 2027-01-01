// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("Config sweeps keeps following a llama-bench restore until the picker unlocks", async (t) => {
  const timers = new Map<number, () => void>();
  const original = Object.getOwnPropertyDescriptor(globalThis, "window");
  t.after(() => {
    view.close();
    if (original) Object.defineProperty(globalThis, "window", original);
    else Reflect.deleteProperty(globalThis, "window");
  });
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      setInterval(fn: () => void, ms: number) {
        timers.set(ms, fn);
        return ms;
      },
      clearInterval(ms: number) { timers.delete(ms); },
    },
  });
  let terminal = false;
  const bench = {
    job: { status: "running", finishedAt: 123 },
    refresh: async () => { if (terminal) bench.job.status = "done"; },
  };
  const sweeps = { config: {}, runs: [], loaded: {}, runsLoaded: true, live: null };
  const { BenchmarksPage } = loadWithStubs<typeof import("../src/features/benchmarks/benchmarks-page.tsx")>(
    new URL("../src/features/benchmarks/benchmarks-page.tsx", import.meta.url),
    loose({
      react, "react/jsx-runtime": jsxRuntime,
      "@/features/auth": { authFetch: async () => Response.json({}) },
      "@/hooks/use-system": { useSystemInfo: () => ({ memory: {}, cpu: {} }) },
      "./lib/machine-gpus": { machineGpus: () => ({ cards: [] }) },
      "./api/chat-base": { getChatModelStatus: async () => null },
      "./stores/benchmarks-store": { useBenchmarksStore: (select: (s: typeof sweeps) => unknown) => select(sweeps) },
      "./llama-bench/llama-bench-store": {
        useLlamaBenchStore: (select: (s: typeof bench) => unknown) => select(bench),
      },
    }),
  );
  const view = open(BenchmarksPage);
  await view.settle();
  assert.equal(view.find("Tabs")[0].props.value, "benchmark");
  assert.equal(view.find("SweepsModelPicker")[0].props.measuring, bench.job);
  assert.ok(timers.has(1000), "the inactive llama-bench panel cannot own the only poll");
  terminal = true;
  timers.get(1000)!();
  await view.settle();
  assert.equal(view.find("SweepsModelPicker")[0].props.measuring, null);
  assert.equal(timers.has(1000), false);
});

test("Past runs refreshes on refocus only while the panel is mounted", async (t) => {
  const events = new EventTarget();
  const original = Object.getOwnPropertyDescriptor(globalThis, "window");
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "window", original);
    else Reflect.deleteProperty(globalThis, "window");
  });
  Object.defineProperty(globalThis, "window", { configurable: true, value: events });
  let reads = 0;
  const state = { starting: true, job: null, runs: [], loadRuns: async () => ++reads };
  const { LlamaBenchTab } = loadWithStubs<typeof import("../src/features/benchmarks/llama-bench/llama-bench-tab.tsx")>(
    new URL("../src/features/benchmarks/llama-bench/llama-bench-tab.tsx", import.meta.url),
    loose({
      react, "react/jsx-runtime": jsxRuntime,
      "./llama-bench-store": {
        isRunning: () => true,
        useLlamaBenchStore: (select: (s: typeof state) => unknown) => select(state),
      },
    }),
  );
  const view = open(() => LlamaBenchTab({ model: null, variant: null }));
  await view.settle();
  assert.equal(reads, 1);
  events.dispatchEvent(new Event("focus"));
  assert.equal(reads, 2);
  view.close();
  events.dispatchEvent(new Event("focus"));
  assert.equal(reads, 2);
});
