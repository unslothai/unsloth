// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { create } from "zustand";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import type * as Store from "../src/features/benchmarks/stores/benchmarks-store.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const root = new URL("../src/features/benchmarks/", import.meta.url);

function history(reply: () => Promise<Response>) {
  const api = loadWithStubs(new URL("api/bench-runs-api.ts", root), {
    "../lib/benchmark-account": { benchmarkFetch: reply },
  });
  const { useBenchmarksStore: store, DEFAULT_CONFIG } = loadWithStubs<typeof Store>(
    new URL("stores/benchmarks-store.ts", root),
    loose({ zustand: { create }, "../api/bench-runs-api": api, "../lib/bench-math": math }),
  );
  function run(id: string, model: string, sweep: math.SweepKind) {
    return {
      id, model, config: { ...DEFAULT_CONFIG, sweep }, resultCount: 0,
      createdAt: 1, finishedAt: 2, ggufVariant: null, kv: null, context: null,
      meta: {}, outcomes: [], results: [],
    };
  }
  const first = run("first", "Alpha", "spec");
  const other = run("other", "Beta", "kv");
  store.setState({
    runsLoaded: true, runs: [first, other], selectedRunId: first.id,
    loaded: { first, other },
  });
  return { store, first, other, run };
}

for (const removed of ["model", "sweep"]) {
  test("deleting the last run for a " + removed + " clears only the missing filter", async () => {
    const { store, first, other, run } = history(async () => new Response(null, { status: 204 }));
    const kept = removed === "model" ? run("kept", "Beta", "spec") : run("kept", "Alpha", "kv");
    store.setState({ runs: [first, kept, other] });
    const { HistoryGrid } = loadWithStubs<typeof import("../src/features/benchmarks/components/history-grid.tsx")>(
      new URL("components/history-grid.tsx", root),
      loose({
        react, "react/jsx-runtime": jsxRuntime, "../lib/bench-math": math,
        "../stores/benchmarks-store": {
          useBenchmarksStore: (select: Parameters<typeof store>[0]) => select(store.getState()),
        },
      }),
    );
    const view = open(() => HistoryGrid({ onOpen() {} }));
    await view.settle();
    const [model, sweep] = view.find("Select");
    model.props.onValueChange("Alpha");
    sweep.props.onValueChange("spec");
    await view.settle();
    assert.equal(view.find("button", { "aria-label": "Delete this run" }).length, 1);
    await store.getState().deleteRun(first.id);
    await view.settle();
    assert.deepEqual(view.find("Select").map((s) => s.props.value), [removed === "model" ? "spec" : "Alpha"]);
    assert.equal(view.find("button", { "aria-label": "Delete this run" }).length, 1);
    assert.equal(view.find("span", { title: kept.model }).length, 1);
    view.close();
  });
}

test("a 503 leaves the selected run cached and retryable without refreshing", async () => {
  let calls = 0;
  const { store, first, other } = history(async () => new Response(null, { status: ++calls === 1 ? 503 : 204 }));
  await store.getState().deleteRun(first.id);
  assert.match(store.getState().error ?? "", /503/);
  assert.deepEqual(store.getState().runs, [first, other]);
  assert.equal(store.getState().loaded.first, first);
  assert.equal(store.getState().selectedRunId, first.id);
  await store.getState().deleteRun(first.id);
  assert.equal(calls, 2);
  assert.equal(store.getState().error, null);
  assert.deepEqual(store.getState().runs, [other]);
  assert.deepEqual(store.getState().loaded, { other });
  assert.equal(store.getState().selectedRunId, null);
});

for (const status of [204, 503]) {
  test("a late DELETE " + status + " leaves reset history alone", async () => {
    let finish!: (response: Response) => void;
    const { store, first } = history(() => new Promise((resolve) => { finish = resolve; }));
    const pending = store.getState().deleteRun(first.id);
    store.setState(store.getInitialState(), true);
    const reset = store.getState();
    finish(new Response(null, { status }));
    await pending;
    assert.equal(store.getState(), reset);
  });
}

test("a delayed delete keeps a later selection across a history refresh", async () => {
  let finish!: (response: Response) => void;
  const { store, first, other } = history(() => new Promise((resolve) => { finish = resolve; }));
  const pending = store.getState().deleteRun(first.id);
  assert.equal(store.getState().loaded.first, first);
  await store.getState().selectRun(other.id);
  store.setState({ runs: [{ ...first }, other] });
  finish(new Response(null, { status: 204 }));
  await pending;
  assert.deepEqual(store.getState().runs, [other]);
  assert.equal(store.getState().selectedRunId, other.id);
  assert.deepEqual(store.getState().loaded, { other });
});

for (const status of [204, 503]) {
  test("a late DELETE " + status + " ignores a replacement with the same ID", async () => {
    let finish!: (response: Response) => void;
    const { store, first } = history(() => new Promise((resolve) => { finish = resolve; }));
    const pending = store.getState().deleteRun(first.id);
    const replacement = { ...first, createdAt: first.createdAt + 1 };
    store.setState(store.getInitialState(), true);
    store.setState({
      runsLoaded: true, runs: [replacement], selectedRunId: first.id,
      loaded: { first: replacement }, error: "new state",
    });
    const current = store.getState();
    finish(new Response(null, { status }));
    await pending;
    assert.equal(store.getState(), current);
  });
}
