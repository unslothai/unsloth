// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { create } from "zustand";
import * as transition from "../src/lib/account-transition.ts";

import { loadWithStubs } from "./helpers/module-stubs.ts";

const RUNNING = { id: "llama-bench-1", status: "running", error: null, notice: null };

type Job = Omit<typeof RUNNING, "error" | "notice"> & {
  error: string | null;
  notice: string | null;
};

function world(server: {
  job: Job | null;
  reads?: "fail";
  lists?: "fail";
  start?: () => Promise<Job>;
  active?: () => boolean;
}) {
  const calls = { starts: [] as unknown[][], lists: 0 };
  const { useLlamaBenchStore } = loadWithStubs<{
    useLlamaBenchStore: {
      getState: () => {
        start: (pick: { model: string; variant: string | null } | null) => Promise<void>;
        refresh: () => Promise<void>;
        job: Job | null;
        starting: boolean;
        error: string | null;
      };
    };
  }>(
    new URL("../src/features/benchmarks/llama-bench/llama-bench-store.ts", import.meta.url),
    {
      zustand: { create },
      "zustand/middleware": { persist: (init: unknown) => init, createJSONStorage: () => undefined },
      "../lib/benchmark-account": { benchmarkAccountActive: server.active ?? (() => true) },
      "./llama-bench-api": {
        startLlamaBench: async (...args: unknown[]) => {
          calls.starts.push(args);
          return server.start ? server.start() : RUNNING;
        },
        getLlamaBenchStatus: async () => {
          if (server.reads === "fail") throw new Error("offline");
          return { available: true, restores: true, job: server.job };
        },
        listLlamaBenchRuns: async () => {
          calls.lists++;
          if (server.lists === "fail") throw new Error("offline");
          return [];
        },
        cancelLlamaBench: async () => undefined,
        deleteLlamaBenchRun: async () => undefined,
      },
    },
  );
  return { state: () => useLlamaBenchStore.getState(), calls };
}

test("a run sends the pick, and its end reports the error and the notice", async () => {
  const server: Parameters<typeof world>[0] = { job: RUNNING };
  const { state, calls } = world(server);
  const pick = { model: "org/Llama-GGUF", variant: "Q8_0" };
  await state().start(pick);
  assert.deepEqual(calls.starts[0]?.[1], pick);
  await state().refresh();
  assert.equal(state().error, null);
  server.job = { ...RUNNING, status: "error", error: "Out of memory.", notice: "Load it again." };
  await state().refresh();
  assert.equal(state().error, "Out of memory. Load it again.");
  assert.equal(calls.lists, 1);
  // Only the end itself reloads the list.
  await state().refresh();
  assert.equal(calls.lists, 1);
});

test("a run that ended while the page was closed is still reported, once", async () => {
  const ended = { ...RUNNING, status: "error", error: "Out of memory.", notice: "Load it again." };
  const { state, calls } = world({ job: ended });
  await state().refresh();
  assert.equal(state().error, "Out of memory. Load it again.");
  await state().refresh();
  assert.equal(calls.lists, 1);
});

test("a failed read of the saved runs is retried", async () => {
  const server: Parameters<typeof world>[0] = {
    job: { ...RUNNING, status: "done" },
    lists: "fail",
  };
  const { state, calls } = world(server);
  await state().refresh();
  server.lists = undefined;
  await state().refresh();
  assert.equal(calls.lists, 2);
  await state().refresh();
  assert.equal(calls.lists, 2);
});

test("a failed read keeps following the run", async () => {
  const server: Parameters<typeof world>[0] = { job: RUNNING };
  const { state } = world(server);
  await state().start(null);
  server.reads = "fail";
  await state().refresh();
  assert.equal(state().job?.status, "running");
});

test("a start whose answer was lost follows the run; a refused one says why", async () => {
  const server: Parameters<typeof world>[0] = {
    job: RUNNING,
    start: async () => {
      throw new Error("Failed to fetch");
    },
  };
  const { state } = world(server);
  await state().start(null);
  assert.equal(state().job?.id, RUNNING.id);
  assert.equal(state().error, null);

  const idle = world({ ...server, job: null });
  await idle.state().start(null);
  assert.equal(idle.state().error, "Failed to fetch");
  assert.equal(idle.state().starting, false);
});

test("a late start response or status cannot adopt a job after the account changes", async () => {
  let active = true;
  const { state, calls } = world({
    job: { ...RUNNING, status: "done" },
    active: () => active,
    start: async () => {
      active = false;
      return RUNNING;
    },
  });
  await state().start(null);
  assert.equal(state().job, null);
  assert.equal(state().starting, false);
  await state().refresh();
  assert.equal(state().job, null);
  assert.equal(calls.lists, 0);
  await state().start(null);
  assert.equal(calls.starts.length, 1);
});

test("llama-bench scopes storage, dispatch and retries to the original account", async (t) => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, "window");
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, "window", previous);
    else Reflect.deleteProperty(globalThis, "window");
  });
  let account = "a";
  let switchBeforeRetry = false;
  const data = new Map<string, string>();
  const localStorage = {
    getItem: (key: string) => key === transition.BROWSER_ACCOUNT_KEY ? account : data.get(key) ?? null,
    setItem: (key: string, value: string) => data.set(key, value),
    removeItem: (key: string) => data.delete(key),
  };
  Object.defineProperty(globalThis, "window", { configurable: true, value: { localStorage } });
  const requests: string[] = [];
  const authFetch = async (
    url: string,
    init: RequestInit,
    options: { beforeRetry: () => void; retryNetworkErrors?: boolean },
  ) => {
    requests.push(url);
    if (init.method === "POST") assert.equal(options.retryNetworkErrors, false);
    if (switchBeforeRetry) account = "b";
    options.beforeRetry();
    return Response.json({ runs: [] });
  };
  const modules = new URL("../src/features/benchmarks/", import.meta.url);
  const middleware = await import("zustand/middleware");
  function open() {
    const policy = loadWithStubs(new URL("lib/benchmark-account.ts", modules), {
      "@/features/auth": { authFetch, hasAuthToken: () => true },
      "@/lib/account-transition": transition,
    });
    const api = loadWithStubs<typeof import("../src/features/benchmarks/llama-bench/llama-bench-api.ts")>(
      new URL("llama-bench/llama-bench-api.ts", modules),
      { "../lib/benchmark-account": policy },
    );
    const store = loadWithStubs<typeof import("../src/features/benchmarks/llama-bench/llama-bench-store.ts")>(
      new URL("llama-bench/llama-bench-store.ts", modules),
      {
        zustand: { create },
        "zustand/middleware": middleware,
        "../lib/benchmark-account": policy,
        "./llama-bench-api": api,
      },
    );
    return { api, state: store.useLlamaBenchStore.getState() };
  }
  const { api, state } = open();
  state.setConfig({ repetitions: 9 });
  assert.equal(open().state.config.repetitions, 9);
  const actions = [
    () => api.getLlamaBenchStatus(),
    () => api.startLlamaBench(state.config, { model: "org/model", variant: "Q8_0" }),
    () => api.cancelLlamaBench("job/a"),
    () => api.listLlamaBenchRuns(),
    () => api.deleteLlamaBenchRun("job/a"),
  ];
  for (const send of actions) await send();
  assert.match(requests[2]!, /run\?expected_id=job%2Fa$/);
  switchBeforeRetry = true;
  for (const send of actions) {
    account = "a";
    await assert.rejects(send(), /account changed/);
    const count = requests.length;
    await assert.rejects(send(), /account changed/);
    assert.equal(requests.length, count);
  }
  const other = open().state;
  assert.equal(other.config.repetitions, 5);
  other.setConfig({ repetitions: 3 });
  state.setConfig({ repetitions: 8 });
  assert.equal(open().state.config.repetitions, 3);
});

for (const failure of ["HTTP", "transport"]) {
  test(`a failed ${failure} stop can be retried once on the same running job`, async () => {
    const modules = new URL("../src/features/benchmarks/llama-bench/", import.meta.url);
    const stops: string[] = [];
    const policy = {
      benchmarkAccountActive: () => true,
      benchmarkFetch: async (url: string, init: RequestInit) => {
        if (url.endsWith("/status")) return Response.json({ job: RUNNING });
        assert.equal(init.method, "DELETE");
        stops.push(url);
        if (stops.length === 1) {
          if (failure === "transport") throw new TypeError("offline");
          return Response.json({ detail: "temporarily unavailable" }, { status: 503 });
        }
        return Response.json({ job: RUNNING });
      },
    };
    const api = loadWithStubs(new URL("llama-bench-api.ts", modules), {
      "../lib/benchmark-account": policy,
    });
    const { useLlamaBenchStore: store } = loadWithStubs<typeof import("../src/features/benchmarks/llama-bench/llama-bench-store.ts")>(
      new URL("llama-bench-store.ts", modules),
      {
        zustand: { create },
        "zustand/middleware": { persist: (init: unknown) => init, createJSONStorage: () => undefined },
        "../lib/benchmark-account": policy,
        "./llama-bench-api": api,
      },
    );
    const { refresh, cancel } = store.getState();
    await refresh();
    await Promise.all([cancel(RUNNING.id), cancel(RUNNING.id)]);
    assert.equal(stops.length, 1);
    await refresh();
    assert.match(store.getState().error ?? "", failure === "HTTP" ? /temporarily unavailable/ : /offline/);
    assert.equal(store.getState().stoppingId, null);
    await cancel(RUNNING.id);
    await refresh();
    await cancel(RUNNING.id);
    assert.equal(store.getState().error, null);
    assert.equal(store.getState().stoppingId, RUNNING.id);
    assert.deepEqual(stops, Array(2).fill("/api/benchmarks/llama-bench/run?expected_id=" + RUNNING.id));
  });
}

function withTransport(benchmarkFetch: (url: string, init?: RequestInit) => Promise<Response>) {
  const modules = new URL("../src/features/benchmarks/llama-bench/", import.meta.url);
  const policy = { benchmarkAccountActive: () => true, benchmarkFetch };
  const api = loadWithStubs(new URL("llama-bench-api.ts", modules), {
    "../lib/benchmark-account": policy,
  });
  return loadWithStubs<typeof import("../src/features/benchmarks/llama-bench/llama-bench-store.ts")>(
    new URL("llama-bench-store.ts", modules),
    {
      zustand: { create },
      "zustand/middleware": { persist: (init: unknown) => init, createJSONStorage: () => undefined },
      "../lib/benchmark-account": policy,
      "./llama-bench-api": api,
    },
  ).useLlamaBenchStore;
}

test("a failed Past runs delete explains the failure and can be retried", async () => {
  let attempts = 0;
  const store = withTransport(async (url, init) => {
    if (init?.method !== "DELETE") return Response.json({ runs: [{ id: "saved" }] });
    assert.equal(url, "/api/benchmarks/runs/saved");
    return new Response(null, { status: ++attempts === 1 ? 503 : 204 });
  });
  const { loadRuns, show, remove } = store.getState();
  await loadRuns();
  show("saved");
  await remove("saved");
  assert.match(store.getState().deleteError ?? "", /503/);
  assert.equal(store.getState().shownId, "saved");
  assert.equal(store.getState().runs.length, 1);
  await remove("saved");
  assert.equal(store.getState().deleteError, null);
  assert.equal(store.getState().shownId, null);
  assert.equal(store.getState().runs.length, 0);
});

test("a stale idle poll cannot replace a newly started job", async () => {
  let release!: (response: Response) => void;
  const idle = new Promise<Response>((resolve) => { release = resolve; });
  const store = withTransport(async (url) => url.endsWith("/status") ? idle : Response.json(RUNNING));
  const read = store.getState().refresh();
  await store.getState().start(null);
  assert.equal(store.getState().job?.id, RUNNING.id);
  release(Response.json({ job: null, available: true, restores: true, model: "test" }));
  await read;
  assert.equal(store.getState().job?.id, RUNNING.id);
});

test("an older running poll cannot supersede a later terminal status", async () => {
  let release!: (response: Response) => void;
  const earlier = new Promise<Response>((resolve) => { release = resolve; });
  let reads = 0;
  const store = withTransport(async (url) => {
    if (!url.endsWith("/status")) return Response.json({ runs: [] });
    if (++reads === 1) return earlier;
    return Response.json({ job: { ...RUNNING, status: "done" } });
  });
  const first = store.getState().refresh();
  await store.getState().refresh();
  release(Response.json({ job: RUNNING }));
  await first;
  assert.equal(store.getState().job?.status, "done");
});

test("a Past runs refresh started before deletion cannot bring the removed run back", async () => {
  let release!: (response: Response) => void;
  const slow = new Promise<Response>((resolve) => { release = resolve; });
  let reads = 0;
  const saved = { runs: [{ id: "saved" }] };
  const store = withTransport(async (_url, init) => {
    if (init?.method === "DELETE") return new Response(null, { status: 204 });
    return ++reads === 1 ? Response.json(saved) : slow;
  });
  const { loadRuns, remove } = store.getState();
  await loadRuns();
  const before = loadRuns();
  await remove("saved");
  release(Response.json(saved));
  await before;
  assert.deepEqual(store.getState().runs, []);
});

test("a late Past runs list cannot erase a subsequently saved result", async () => {
  let release!: (response: Response) => void;
  const slow = new Promise<Response>((resolve) => { release = resolve; });
  let reads = 0;
  const store = withTransport(async (url) => {
    if (url.endsWith("/status")) return Response.json({ job: { ...RUNNING, status: "done" } });
    return ++reads === 1 ? slow : Response.json({ runs: [{ id: RUNNING.id }] });
  });
  const before = store.getState().loadRuns();
  await store.getState().refresh();
  release(Response.json({ runs: [] }));
  await before;
  assert.equal(store.getState().reportedId, RUNNING.id);
  assert.equal(store.getState().runs[0]?.id, RUNNING.id);
});

test("Past runs clears a deleted selection only after a successful peer refresh", async () => {
  const removed = { id: "removed" };
  const kept = { id: "kept" };
  const replies = [
    Response.json({ runs: [removed, kept] }),
    new Response(null, { status: 503 }),
    Response.json({ runs: [removed, kept] }),
    Response.json({ runs: [kept] }),
  ];
  const store = withTransport(async () => replies.shift()!);
  const { loadRuns, show } = store.getState();
  await loadRuns();
  show(removed.id);
  assert.equal(await loadRuns(), false);
  assert.equal(store.getState().shownId, removed.id);
  await loadRuns();
  assert.equal(store.getState().shownId, removed.id);
  await loadRuns();
  assert.equal(store.getState().shownId, null);
  assert.deepEqual(store.getState().runs, [kept]);
});
