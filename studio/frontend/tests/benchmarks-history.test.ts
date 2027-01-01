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

function history(reply: () => Promise<Response>, active = () => true) {
  const account = { benchmarkFetch: reply, benchmarkAccountActive: active };
  const api = loadWithStubs(new URL("api/bench-runs-api.ts", root), {
    "../lib/benchmark-account": account,
  });
  const { useBenchmarksStore: store, DEFAULT_CONFIG } = loadWithStubs<typeof Store>(
    new URL("stores/benchmarks-store.ts", root),
    loose({
      zustand: { create }, "../api/bench-runs-api": api, "../lib/bench-math": math,
      "../lib/benchmark-account": account,
    }),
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
  test("deleting the last run for a " + removed + " clears only the missing filter", async (t) => {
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
    t.after(() => view.close());
    await view.settle();
    const [model, sweep] = view.find("Select");
    model.props.onValueChange("Alpha");
    sweep.props.onValueChange("spec");
    await view.settle();
    const buttons = () => view.find("button", { "aria-label": "Delete this run" });
    assert.equal(buttons().length, 1);
    await store.getState().deleteRun(first.id);
    await view.settle();
    assert.deepEqual(view.find("Select").map((s) => s.props.value), [removed === "model" ? "spec" : "Alpha"]);
    assert.equal(buttons().length, 1);
    assert.equal(view.find("span", { title: kept.model }).length, 1);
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

function deferredResponse() {
  let resolve!: (response: Response) => void;
  const promise = new Promise<Response>((done) => { resolve = done; });
  return { promise, resolve };
}

for (const status of [204, 503]) {
  for (const change of ["reset", "account", "replacement"]) {
    test(`a late DELETE ${status} leaves History alone after ${change}`, async () => {
      const pending = deferredResponse();
      let active = true;
      const { store, first } = history(() => pending.promise, () => active);
      const deletion = store.getState().deleteRun(first.id);
      if (change === "reset") store.setState(store.getInitialState(), true);
      if (change === "account") active = false;
      if (change === "replacement") store.setState({ runs: [{ ...first, createdAt: 3 }] });
      const current = store.getState();
      pending.resolve(new Response(null, { status }));
      await deletion;
      assert.equal(store.getState(), current);
    });
  }
}

test("a delayed delete keeps a later selection across a history refresh", async () => {
  const pending = deferredResponse();
  const { store, first, other } = history(() => pending.promise);
  const deletion = store.getState().deleteRun(first.id);
  assert.equal(store.getState().loaded.first, first);
  await store.getState().selectRun(other.id);
  store.setState({ runs: [{ ...first }, other] });
  pending.resolve(new Response(null, { status: 204 }));
  await deletion;
  assert.deepEqual(store.getState().runs, [other]);
  assert.equal(store.getState().selectedRunId, other.id);
  assert.deepEqual(store.getState().loaded, { other });
});
