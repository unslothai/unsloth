// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { create } from "zustand";

import { loadWithStubs } from "./helpers/module-stubs.ts";

const RUNNING = { id: "llama-bench-1", status: "running", error: null, notice: null };

type Job = Omit<typeof RUNNING, "error" | "notice"> & {
  error: string | null;
  notice: string | null;
};

function world(server: { job: Job | null; reads?: "fail"; lists?: "fail"; start?: () => Promise<Job> }) {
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
      "zustand/middleware": { persist: (init: unknown) => init },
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
