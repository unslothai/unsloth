// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as deletion from "../src/features/benchmark/lib/delete-runs.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

async function history(failOnce?: string, delayedList = 0) {
  globalThis.window = new EventTarget() as Window & typeof globalThis;
  const runtime = { phase: "running", runsVersion: 0, bumpRunsVersion: () => { runtime.runsVersion++; } };
  let listCalls = 0;
  let release!: () => void;
  const t = (key: string, options?: { count: number }) =>
    key === "benchmark.history.shotCount" ? `${options?.count}-shot` : key;
  const runs = ["A", "B"].map((id, num_fewshot) => ({
    id, num_fewshot, task: id, model: id, created_at: "2026-12-01", metrics: [], samples: [],
  }));
  let visible = runs;
  const calls: string[] = [];
  let resolveA!: (result: (typeof runs)[number]) => void;
  const first = new Promise((resolve) => { resolveA = resolve; });
  const { BenchmarkHistoryPanel } = loadWithStubs<
    typeof import("../src/features/benchmark/components/benchmark-history-panel.tsx")
  >(new URL("../src/features/benchmark/components/benchmark-history-panel.tsx", import.meta.url),
    loose({
      react, "react/jsx-runtime": jsxRuntime,
      "@/i18n": { useT: () => t },
      "@/hooks": { useDebouncedValue: (value: string) => value },
      "../lib/run-headline": { runHeadline: () => ({ label: "accuracy" }) },
      "../lib/delete-runs": deletion,
      "../stores/benchmark-runtime-store": {
        useBenchmarkRuntimeStore: (select: (s: typeof runtime) => unknown) => select(runtime),
      },
      "../api/benchmark-api": {
        listBenchmarkRuns: async () => {
          if (++listCalls !== delayedList) return { runs: visible };
          await new Promise<void>((resolve) => { release = resolve; });
          return { runs: runs.slice(0, 1) };
        },
        exportBenchmarkRuns: async (ids: string[]) => { calls.push(...ids); },
        deleteBenchmarkRun: async () => ({}),
        getBenchmarkRunDetail: async (id: string) => {
          calls.push(id);
          if (id === failOnce) {
            failOnce = undefined;
            throw new Error("Detail unavailable");
          }
          return id === "A" ? first : runs[1];
        },
      },
    }),
  );
  const view = open(BenchmarkHistoryPanel);
  await view.settle();
  const removeA = () => {
    visible = runs.slice(1);
    window.dispatchEvent(new Event("focus"));
  };
  return { view, calls, runtime, removeA, release: () => release(), finish: () => resolveA(runs[0]) };
}

test("Back discards a slow detail even if a newer run has already opened", async () => {
  const { view, calls, finish } = await history();
  view.find("button")[0].props.onClick();
  await view.settle();
  await view.click("benchmark.history.back");
  view.find("button")[2].props.onClick();
  await view.settle();
  assert.deepEqual(calls, ["A", "B"]);
  assert.equal(view.find("p", { title: "B" }).length, 1);
  finish();
  await view.settle();
  assert.equal(view.find("p", { title: "B" }).length, 1);
  view.close();
});

test("Back during Compare returns to the list and stops loading further runs", async () => {
  const { view, calls, finish } = await history();
  for (const box of view.find("Checkbox")) box.props.onCheckedChange(true);
  await view.settle();
  await view.click("benchmark.history.compare");
  assert.deepEqual(calls, ["A"]);
  await view.click("benchmark.history.back");
  assert.equal(view.find("Checkbox", { checked: true }).length, 2);
  finish();
  await view.settle();
  assert.deepEqual(calls, ["A"]);
  assert.equal(view.find("Checkbox", { checked: true }).length, 2);
  view.close();
});

for (const failed of ["A", "B"]) {
  test("Compare reports an unavailable " + failed + " and keeps the selection for retry", async () => {
    const { view, finish } = await history(failed);
    finish();
    for (const box of view.find("Checkbox")) box.props.onCheckedChange(true);
    await view.settle();
    await view.click("benchmark.history.compare");
    assert.equal(view.find("ErrorNote")[0]?.props.children, "Detail unavailable");
    assert.equal(view.find("Checkbox", { checked: true }).length, 2);
    await view.click("benchmark.history.compare");
    for (const title of ["A", "B"]) assert.equal(view.find("p", { title }).length, 1);
    await view.click("benchmark.history.back");
    assert.equal(view.find("ErrorNote").length, 0);
    view.close();
  });
}

test("a slow mid-run list cannot hide a newly completed run", async () => {
  const { view, runtime, release } = await history(undefined, 1);
  runtime.phase = "success";
  await view.settle();
  assert.equal(view.find("span", { title: "B" }).length, 1);
  release();
  await view.settle();
  assert.equal(view.find("span", { title: "B" }).length, 1);
  view.close();
});

test("a pending refresh cannot restore a deleted row", async () => {
  const { view, release } = await history(undefined, 2);
  await view.click("benchmark.history.refresh");
  view.find("button", { title: "common.delete" })[0].props.onClick();
  await view.settle();
  await view.click("common.delete");
  assert.equal(view.find("span", { title: "A" }).length, 0);
  release();
  await view.settle();
  assert.equal(view.find("span", { title: "A" }).length, 0);
  view.close();
});

for (const mode of ["selected", "detail", "compare", "loading"]) {
  test("a peer deletion clears a stale " + mode + " but preserves surviving rows", async () => {
    const { view, calls, removeA, finish } = await history();
    if (mode !== "loading") finish();
    if (mode === "detail") {
      view.find("button")[0].props.onClick();
    } else {
      for (const box of view.find("Checkbox")) box.props.onCheckedChange(true);
      await view.settle();
      if (mode !== "selected") await view.click("benchmark.history.compare");
    }
    await view.settle();
    if (mode === "detail" || mode === "compare") {
      assert.equal(view.find("p", { title: "A" }).length, 1);
    }
    removeA();
    await view.settle();
    finish();
    await view.settle();
    assert.equal(view.find("p", { title: "A" }).length, 0);
    assert.equal(view.find("span", { title: "A" }).length, 0);
    assert.equal(view.find("span", { title: "B" }).length, 1);
    if (mode === "selected") {
      assert.equal(view.find("Checkbox", { checked: true }).length, 1);
      await view.click("benchmark.history.export");
      assert.deepEqual(calls, ["B"]);
    }
    view.close();
  });
}

test("the list and comparison identify both zero-shot and few-shot scores", async () => {
  const { view, finish } = await history();
  finish();
  for (const [model, shots] of [["A", "0-shot"], ["B", "1-shot"]]) {
    assert.match(view.find("span", { title: model })[0].props.children, new RegExp(shots));
  }
  for (const box of view.find("Checkbox")) box.props.onCheckedChange(true);
  await view.settle();
  await view.click("benchmark.history.compare");
  for (const [model, shots] of [["A", "0-shot"], ["B", "1-shot"]]) {
    assert.ok(view.find("p", { title: model })[0].props.children.includes(shots));
  }
  view.close();
});
