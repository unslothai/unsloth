// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { create } from "zustand";

import * as restoreRules from "../src/features/benchmarks/llama-bench/llama-bench-restore.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const CHAT = {
  active_model: "unsloth/Qwen3-4B-GGUF",
  gguf_variant: "Q4_K_M",
  is_gguf: true,
};
const EMPTY = { active_model: null, gguf_variant: null, is_gguf: true };
const JOB = {
  id: "llama-bench-0123456789ab",
  status: "running",
  rows: [],
  error: null,
};

function world(readJob: () => Promise<unknown>, readStatus?: () => unknown) {
  const calls = { restore: [] as unknown[], release: [] as string[] };
  let unloaded = false;
  const { useLlamaBenchStore } = loadWithStubs<{
    useLlamaBenchStore: {
      getState: () => {
        start: (model: string | null, variant: string | null) => Promise<void>;
        refresh: () => Promise<void>;
        phase: string;
        error: string | null;
        pendingRestore: { jobId: string | null } | null;
      };
    };
  }>(
    new URL(
      "../src/features/benchmarks/llama-bench/llama-bench-store.ts",
      import.meta.url,
    ),
    {
      "@/features/chat": {
        getInferenceStatus: async () => (unloaded ? EMPTY : CHAT),
        loadModel: async () => undefined,
        useChatRuntimeStore: {
          getState: () => ({ hydratePersistedSettings: async () => undefined }),
        },
      },
      zustand: { create },
      "zustand/middleware": { persist: (init: unknown) => init },
      "../api/bench-runner": {
        restore: async (...args: unknown[]) => void calls.restore.push(args),
      },
      "../api/bench-runs-api": {
        releaseBenchLease: async (holder: string) =>
          void calls.release.push(holder),
      },
      "../api/chat-base": {
        chatBaseLoad: (status: { active_model: string | null }) => ({
          model_path: status.active_model,
        }),
      },
      "./llama-bench-api": {
        startLlamaBench: async () => {
          unloaded = true;
          return JOB;
        },
        getLlamaBenchJob: readJob,
        getLlamaBenchStatus: async () => readStatus?.() ?? null,
        listLlamaBenchRuns: async () => [],
        cancelLlamaBench: async () => undefined,
        deleteLlamaBenchRun: async () => undefined,
      },
      "./llama-bench-restore": restoreRules,
    },
  );
  return { store: useLlamaBenchStore, calls };
}

// The store sleeps a second between reads.
(globalThis as { window?: unknown }).window = {
  setTimeout: (done: () => void) => setTimeout(done, 0),
};

test("a finished run puts chat's model back under the run's lease, then lets it go", async () => {
  const { store, calls } = world(async () => ({ ...JOB, status: "done" }));
  await store.getState().start(null, null);
  assert.equal(calls.restore.length, 1);
  assert.equal((calls.restore[0] as unknown[])[2], JOB.id);
  assert.deepEqual(calls.release, [JOB.id]);
  assert.equal(store.getState().pendingRestore, null);
  assert.equal(store.getState().phase, "idle");
});

test("a run the tab can no longer read is not treated as finished", async () => {
  const { store, calls } = world(async () => {
    throw new Error("Reading llama-bench failed (502)");
  });
  await store.getState().start(null, null);
  // llama-bench may still hold the GPU: loading chat's model now would land on top of it,
  // and dropping the lease would let a sweep start beside it.
  assert.deepEqual(calls.restore, []);
  assert.deepEqual(calls.release, []);
  // The restore stays owed to this run, for the next refresh that can read it.
  assert.equal(store.getState().pendingRestore?.jobId, JOB.id);
  assert.equal(store.getState().phase, "idle");
  assert.match(store.getState().error ?? "", /502\)\. Reopen this tab/);
});

test("the restore a lost run still owes is paid by the next refresh that reads it finished", async () => {
  let reachable = false;
  const finished = { ...JOB, status: "done" };
  const { store, calls } = world(
    async () => {
      if (!reachable) throw new Error("Reading llama-bench failed (502)");
      return finished;
    },
    () => ({ available: true, job: finished }),
  );
  await store.getState().start(null, null);
  assert.deepEqual(calls.restore, []);
  reachable = true;
  await store.getState().refresh();
  assert.equal(calls.restore.length, 1);
  assert.equal((calls.restore[0] as unknown[])[2], JOB.id);
  assert.deepEqual(calls.release, [JOB.id]);
  assert.equal(store.getState().pendingRestore, null);
});
