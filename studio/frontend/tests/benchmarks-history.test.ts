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

test("a delayed History refresh cannot restore a deleted row or lose a newly saved run", async () => {
  let finish!: (response: Response) => void;
  let firstRequest = true;
  const { store, first, other, run } = history(async () => {
    if (!firstRequest) return new Response(null, { status: 204 });
    firstRequest = false;
    return new Promise<Response>((resolve) => { finish = resolve; });
  });
  const saved = run("saved", "Gamma", "kv");
  const refresh = store.getState().refreshRuns();
  await store.getState().deleteRun(first.id);
  finish(Response.json({ runs: [saved, first, other] }));
  await refresh;
  assert.deepEqual(store.getState().runs.map((r) => r.id), ["saved", "other"]);
});

for (const status of [200, 404]) {
  test("a late detail " + status + " after deletion leaves History alone", async () => {
    let finish!: (response: Response) => void;
    let calls = 0;
    const { store, first, other } = history(async () => {
      if (++calls === 2) return new Response(null, { status: 204 });
      return new Promise<Response>((resolve) => { finish = resolve; });
    });
    store.setState({ loaded: { other } });
    const detail = store.getState().selectRun(first.id);
    await store.getState().deleteRun(first.id);
    finish(Response.json(first, { status }));
    await detail;
    assert.deepEqual(store.getState().loaded, { other });
    assert.equal(store.getState().error, null);
  });
}

test("the newer History refresh wins if requests finish in reverse order", async () => {
  let finish!: (response: Response) => void;
  let calls = 0;
  const { store, first, other } = history(async () => {
    if (++calls === 2) return Response.json({ runs: [other] });
    return new Promise<Response>((resolve) => { finish = resolve; });
  });
  const earlier = store.getState().refreshRuns();
  await store.getState().refreshRuns();
  finish(Response.json({ runs: [first, other] }));
  await earlier;
  assert.deepEqual(store.getState().runs, [other]);
});

test("a peer finishing a run invalidates partial details before export", async () => {
  const { store, first, other } = history(async () => Response.json({ runs: [first, other] }));
  store.setState({ loaded: { first: { ...first, finishedAt: null }, other } });
  await store.getState().refreshRuns();
  assert.equal(store.getState().selectedRunId, first.id);
  assert.deepEqual(store.getState().loaded, { other });
});

test("a peer deletion removes the stale selection and cached details", async () => {
  const { store, other } = history(async () => Response.json({ runs: [other] }));
  await store.getState().refreshRuns();
  assert.equal(store.getState().selectedRunId, null);
  assert.deepEqual(store.getState().loaded, { other });
});

test("a late partial detail cannot replace a peer's finished run", async () => {
  let finish!: (response: Response) => void;
  let calls = 0;
  const { store, first } = history(async () => {
    if (++calls === 1) return new Promise<Response>((resolve) => { finish = resolve; });
    return Response.json(calls === 2 ? { runs: [first] } : first);
  });
  const partial = { ...first, finishedAt: null };
  store.setState({ loaded: {}, runs: [partial] });
  const late = store.getState().selectRun(first.id);
  await store.getState().refreshRuns();
  await store.getState().selectRun(first.id);
  finish(Response.json(partial));
  await late;
  assert.deepEqual(store.getState().loaded.first, first);
});
