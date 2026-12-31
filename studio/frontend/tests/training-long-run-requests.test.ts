// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Detail = { config: object; metrics: object; run: object };
type HistoryApi = {
  getTrainingRun: (id: string, signal?: AbortSignal, options?: { metrics?: boolean }) => Promise<Detail>;
  listNewestTrainingRuns: (wanted: number) => Promise<{ runs: { id: string }[]; total: number }>;
};

function historyApi(answer: (url: URL) => object) {
  const urls: string[] = [];
  const api = loadWithStubs<HistoryApi>(
    new URL("../src/features/training/api/history-api.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string) => {
          urls.push(path);
          const url = new URL(path, "http://studio");
          if (Number(url.searchParams.get("limit")) > 200) return new Response("{}", { status: 422 });
          return Response.json(answer(url));
        },
      },
      "@/lib/format-fastapi-error": { readFastApiError: async () => "refused" },
    },
  );
  return { api, urls };
}

test("a run is asked for with its history unless the caller only needs its config", async () => {
  const { api, urls } = historyApi(() => ({}));
  await api.getTrainingRun("a/b");
  await api.getTrainingRun("a/b", undefined, { metrics: false });
  assert.deepEqual(urls, [
    "/api/train/runs/a%2Fb",
    "/api/train/runs/a%2Fb?include_metrics=false",
  ]);
  for (const caller of [
    "studio/live-training-view.tsx",
    "training/hooks/use-duplicate-training-run.ts",
    "training/lib/resume-training-run.ts",
  ]) {
    const source = readSrc(`features/${caller}`);
    assert.match(source, /getTrainingRun\([^)]*\{ metrics: false \}\)/, caller);
  }
});

test("more than 200 loaded cards are read again in pages the server accepts", async () => {
  const all = Array.from({ length: 260 }, (_, i) => ({ id: `run-${i}` }));
  const { api, urls } = historyApi((url) => {
    const at = Number(url.searchParams.get("offset"));
    const limit = Number(url.searchParams.get("limit"));
    return { runs: all.slice(at, at + limit), total: all.length };
  });
  const { runs, total } = await api.listNewestTrainingRuns(252);
  assert.deepEqual(runs, all.slice(0, 252));
  assert.equal(total, 260);
  assert.equal(urls.length, 2);
  await api.listNewestTrainingRuns(12);
  assert.equal(urls.length, 3, "a short list is still one request");
});

test("a list that moved between two requests is read again from the top, three times at most", async () => {
  const named = (count: number) => Array.from({ length: count }, (_, i) => ({ id: `run-${i}` }));
  const offsets = (urls: string[]) =>
    urls.map((path) => Number(new URL(path, "http://studio").searchParams.get("offset")));
  let all = named(260);
  let moves = 1;
  const { api, urls } = historyApi((url) => {
    const at = Number(url.searchParams.get("offset"));
    const page = { runs: all.slice(at, at + 200), total: all.length };
    if (at === 0 && moves-- > 0) all = [{ id: `new-${moves}` }, ...all];
    return page;
  });
  const moved = await api.listNewestTrainingRuns(300);
  assert.deepEqual(moved, { runs: all, total: 261 });
  assert.deepEqual(offsets(urls), [0, 200, 0, 200]);

  urls.length = 0;
  moves = 9;
  const { runs } = await api.listNewestTrainingRuns(300);
  assert.deepEqual(offsets(urls), [0, 200, 0, 200, 0, 200]);
  assert.equal(new Set(runs.map((run) => run.id)).size, runs.length, "no run twice");

  // One run started and one deleted: the count is the same, a run comes twice.
  const { api: swapped, urls: asked } = historyApi((url) => {
    const at = Number(url.searchParams.get("offset"));
    const from = asked.length === 2 ? at - 1 : at;
    return { runs: named(260).slice(from, from + 200), total: 260 };
  });
  assert.deepEqual((await swapped.listNewestTrainingRuns(300)).runs, named(260));
  assert.deepEqual(offsets(asked), [0, 200, 0, 200]);
});

function lifecycle(patch: Record<string, unknown>) {
  const calls = { status: 0, metrics: 0, streamedFrom: [] as unknown[] };
  const cleanups: (() => void)[] = [];
  const state: Record<string, unknown> = {
    jobId: "job-1",
    phase: "training",
    isTrainingRunning: true,
    isStarting: false,
    hasHydrated: true,
    isHydrating: false,
    currentStep: 50,
    lastEventId: null,
    historyPolledTo: null,
    startError: null,
    ...patch,
  };
  for (const name of ["applyStatus", "applyMetrics", "setHydrating", "setHasHydrated", "setSseConnected"]) {
    state[name] = () => {};
  }
  const store = { getState: () => state, subscribe: () => () => {} };
  const { useTrainingRuntimeLifecycle: start } = loadWithStubs<{ useTrainingRuntimeLifecycle: () => void }>(
    new URL("../src/features/training/hooks/use-training-runtime-lifecycle.ts", import.meta.url),
    {
      react: {
        useEffect: (effect: () => () => void) => cleanups.push(effect()),
      },
      "@/features/auth": { hasAuthToken: () => true },
      "@/features/hub": { useHfTokenStore: store },
      "@/i18n": { translate: (key: string) => key },
      "@/lib/native-notifications": {},
      "../api/train-api": {
        getTrainingStatus: async () => ((calls.status += 1), {}),
        getTrainingMetrics: async () => ((calls.metrics += 1), {}),
        isAbortError: () => false,
        streamTrainingProgress: ({ lastEventId }: { lastEventId: unknown }) => {
          calls.streamedFrom.push(lastEventId);
          return new Promise(() => {});
        },
      },
      "../lib/training-status-request": {
        isTrainingStatusRequestCurrent: () => true,
        trainingStatusRequestKey: () => "key",
      },
      "../lib/training-status-poll-owner": { registerTrainingStatusPoller: () => () => {} },
      "../lib/training-stream-scope": {
        createTrainingStreamScope: () => ({ jobId: "job-1" }),
        isTrainingProgressForScope: () => true,
        isTrainingStreamScopeCurrent: () => true,
      },
      "../stores/training-config-store": { useTrainingConfigStore: store },
      "../stores/training-runtime-store": { useTrainingRuntimeStore: store },
    },
  );
  start();
  return { calls, close: () => cleanups.forEach((cleanup) => cleanup()) };
}

function stubPage() {
  const page = Object.assign(new EventTarget(), { hidden: false });
  (globalThis as { document?: unknown }).document = page;
}
const settle = () => new Promise<void>((done) => setImmediate(done));

for (const [name, lastEventId, historyPolledTo, from] of [
  ["steps that /status brought are not streamed again, but the newest one is", 100, 20_000, 19_999],
  ["a stream that is ahead of the last poll goes on where it was", 105, 100, 105],
  ["a page that never streamed asks for the present step", null, 20_000, null],
  ["without a polled history nothing changes", 100, null, 100],
] as const) {
  test(name, async () => {
    stubPage();
    const { calls, close } = lifecycle({ lastEventId, historyPolledTo });
    await settle();
    close();
    assert.deepEqual(calls.streamedFrom, [from]);
  });
}

for (const phase of ["completed", "stopped", "error"]) {
  test(`a run that is ${phase} is no longer asked for metrics, only for its status`, async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout", "setInterval", "Date"] });
    stubPage();
    const { calls, close } = lifecycle({ phase, isTrainingRunning: false });
    await settle();
    const { status, metrics } = calls;
    t.mock.timers.tick(30_000);
    await settle();
    close();
    assert.equal(calls.metrics, metrics);
    assert.equal(calls.status, status + 10, "a run started elsewhere shows as soon as before");
  });
}

test("a stream error during a run that goes on does not stop the metrics", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval", "Date"] });
  stubPage();
  const { calls, close } = lifecycle({ phase: "error", isTrainingRunning: true });
  await settle();
  const { metrics } = calls;
  t.mock.timers.tick(10_000);
  close();
  assert.equal(calls.metrics, metrics + 2);
});
