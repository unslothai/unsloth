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

function world(
  readJob: () => Promise<unknown>,
  readStatus?: () => unknown,
  options: {
    chat?: object;
    answer?: () => Promise<unknown>;
    fileExpired?: boolean;
  } = {},
) {
  const calls = {
    restore: [] as unknown[],
    release: [] as string[],
    loads: 0,
    runIds: [] as string[],
  };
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
        getInferenceStatus: async () => (unloaded ? EMPTY : (options.chat ?? CHAT)),
        loadModel: async () => void calls.loads++,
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
        chatRestoreLoad: (status: { active_model: string | null }) => ({
          model_path: status.active_model,
        }),
        assertNativeFileUsable: () => {
          if (options.fileExpired) throw new Error("file access expired");
        },
        // Chat clears it once the run unloads the model.
        chatNativeFile: () => ({
          activeNativePathToken: unloaded ? null : "picked-file",
          activeNativePathExpiresAtMs: null,
        }),
      },
      "./llama-bench-api": {
        startLlamaBench: async (_config: unknown, runId: string) => {
          calls.runIds.push(runId);
          unloaded = true;
          return options.answer ? options.answer() : { ...JOB, id: runId };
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
  const { store, calls } = world(async () => ({
    ...JOB,
    id: calls.runIds[0],
    status: "done",
  }));
  await store.getState().start(null, null);
  assert.equal(calls.restore.length, 1);
  assert.equal((calls.restore[0] as unknown[])[2], calls.runIds[0]);
  assert.deepEqual((calls.restore[0] as unknown[])[3], {
    activeNativePathToken: "picked-file",
    activeNativePathExpiresAtMs: null,
  });
  assert.deepEqual(calls.release, [calls.runIds[0]]);
  assert.equal(store.getState().pendingRestore, null);
  assert.equal(store.getState().phase, "idle");
});

test("a run that could not reload chat's file never unloads it", async () => {
  const { store, calls } = world(async () => null, undefined, {
    fileExpired: true,
  });
  await store.getState().start("unsloth/Other-GGUF", "Q4_K_M");
  assert.equal(calls.loads, 0);
  assert.deepEqual(calls.runIds, []);
  assert.deepEqual(calls.restore, []);
  assert.equal(store.getState().phase, "idle");
  assert.match(store.getState().error ?? "", /expired/);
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
  assert.equal(store.getState().pendingRestore?.jobId, calls.runIds[0]);
  assert.equal(store.getState().phase, "idle");
  assert.match(store.getState().error ?? "", /502\)\. Reopen this tab/);
});

test("the restore a lost run still owes is paid by the next refresh that reads it finished", async () => {
  let reachable = false;
  const finished = () => ({ ...JOB, id: calls.runIds[0], status: "done" });
  const { store, calls } = world(
    async () => {
      if (!reachable) throw new Error("Reading llama-bench failed (502)");
      return finished();
    },
    () => ({ available: true, job: finished() }),
  );
  await store.getState().start(null, null);
  assert.deepEqual(calls.restore, []);
  reachable = true;
  await store.getState().refresh();
  assert.equal(calls.restore.length, 1);
  assert.equal((calls.restore[0] as unknown[])[2], calls.runIds[0]);
  assert.deepEqual(calls.release, [calls.runIds[0]]);
  assert.equal(store.getState().pendingRestore, null);
});

const lostAnswer = async () => {
  throw new TypeError("Failed to fetch");
};

test("a run whose start answer was lost is followed, and chat goes back under its lease", async () => {
  const { store, calls } = world(
    async () => ({ ...JOB, id: calls.runIds[0], status: "done" }),
    undefined,
    { answer: lostAnswer },
  );
  await store.getState().start(null, null);
  assert.equal(store.getState().error, null);
  assert.equal((calls.restore[0] as unknown[])[2], calls.runIds[0]);
  assert.deepEqual(calls.release, [calls.runIds[0]]);
});

test("a refused start does not adopt another tab's run", async () => {
  const { store, calls } = world(async () => JOB, undefined, {
    answer: async () => {
      throw new Error("A llama-bench run is already going");
    },
  });
  await store.getState().start(null, null);
  assert.match(store.getState().error ?? "", /already going/);
  assert.ok(!calls.release.includes(JOB.id));
});

test("a lost start on an unreachable server leaves the restore owed to that run", async () => {
  const { store, calls } = world(lostAnswer, undefined, { answer: lostAnswer });
  await store.getState().start(null, null);
  assert.deepEqual(calls.restore, []);
  assert.equal(store.getState().pendingRestore?.jobId, calls.runIds[0]);
  assert.match(store.getState().error ?? "", /Reopen this tab/);
});

test("models kept beside chat's stop the run before a pick is loaded", async () => {
  const kept = "unsloth/Qwen3-0.6B-GGUF";
  const { store, calls } = world(async () => null, undefined, {
    chat: { ...CHAT, serving: [CHAT.active_model, kept] },
  });
  await store.getState().start(kept, "Q4_K_M");
  assert.match(store.getState().error ?? "", /Other models are loaded/);
  assert.equal(calls.loads, 0);
  assert.deepEqual(calls.runIds, []);
});

test("a device that only watched a run leaves its lease to the one that owes the restore", async () => {
  const { store, calls } = world(
    async () => ({ ...JOB, status: "done" }),
    () => ({ available: true, job: JOB }),
  );
  await store.getState().refresh();
  assert.deepEqual(calls.restore, []);
  assert.deepEqual(calls.release, []);
  assert.equal(store.getState().phase, "idle");
});

test("a run that failed after a reload shows why", async () => {
  const { store } = world(
    async () => ({ ...JOB, status: "error", error: "failed to load model" }),
    () => ({ available: true, job: JOB }),
  );
  await store.getState().refresh();
  assert.equal(store.getState().error, "failed to load model");
});

test("a tab that wakes up to another device's run does not follow it or free its lease", async () => {
  const { store, calls } = world(async () => JOB);
  await store.getState().start(null, null);
  assert.equal((calls.restore[0] as unknown[])[2], calls.runIds[0]);
  assert.deepEqual(calls.release, [calls.runIds[0]]);
});

test("a model opened as a desktop file is loaded with fresh access to that file", async () => {
  const consumed: unknown[] = [];
  const {
    assertNativeFileUsable,
    withNativeFile,
    chatBaseLoad,
    chatReasoning,
    chatResidentLoad,
    chatRestoreLoad,
  } = loadWithStubs<{
    assertNativeFileUsable: (status: object, file: object) => void;
    chatReasoning: (state: object, status: object) => unknown;
    chatResidentLoad: (status: object) => Record<string, unknown>;
    withNativeFile: (payload: object, file: object | null) => Promise<object>;
    chatRestoreLoad: (status: object) => Record<string, unknown>;
    chatBaseLoad: (status: object) => { load_in_4bit: boolean };
  }>(
    new URL("../src/features/benchmarks/api/chat-base.ts", import.meta.url),
    {
      "@/features/native-intents": {
        consumeNativePathToken: async (...args: unknown[]) => {
          consumed.push(args);
          return { nativePathLease: `lease-${consumed.length}` };
        },
      },
      "@/features/chat": {
        useChatRuntimeStore: { getState: () => ({}) },
        buildLocalTokenCountReasoning: (state: object) => state,
        reasoningCapsFromLoad: (status: { reasoning_style: string }) => ({
          reasoningStyle: status.reasoning_style,
        }),
      },
      "zustand/react/shallow": { useShallow: (f: unknown) => f },
    },
    { relativePassthrough: true },
  );
  const file = { activeNativePathToken: "t", activeNativePathExpiresAtMs: 1 };
  const load = { model_path: "picked.gguf" };
  assert.deepEqual(await withNativeFile(load, file), {
    ...load,
    nativePathLease: "lease-1",
  });
  assert.deepEqual(await withNativeFile(load, file), {
    ...load,
    nativePathLease: "lease-2",
  });
  assert.deepEqual(consumed[0], ["t", "load-model"]);
  assert.equal(await withNativeFile(load, null), load);
  const native = { active_model: "picked", native_load_id: "abc" };
  // The token is gone after the desktop window reloads.
  const lost = { activeNativePathToken: null, activeNativePathExpiresAtMs: null };
  for (const unusable of [file, lost])
    assert.throws(() => assertNativeFileUsable(native, unusable), /expired/);
  const fresh = { ...file, activeNativePathExpiresAtMs: Date.now() + 60_000 };
  assert.doesNotThrow(() => assertNativeFileUsable(native, fresh));
  assert.doesNotThrow(() => assertNativeFileUsable({ active_model: "m" }, lost));
  // Chat's choice, on the measured model's terms: it may not be the model chat has loaded.
  assert.deepEqual(
    chatReasoning(
      { reasoningEnabled: false, supportsReasoning: false },
      { supports_reasoning: true, reasoning_style: "enable_thinking" },
    ),
    {
      reasoningEnabled: false,
      supportsReasoning: true,
      supportsPreserveThinking: false,
      reasoningStyle: "enable_thinking",
    },
  );
  assert.equal(
    chatBaseLoad({ active_model: "m", load_in_4bit: false }).load_in_4bit,
    false,
  );
  assert.equal(
    chatBaseLoad({ active_model: "m", load_in_4bit: null }).load_in_4bit,
    true,
  );

  // A picked GGUF must not inherit chat's engine, but the restore must go back to it.
  const vllm = {
    active_model: "org/checkpoint",
    is_gguf: false,
    engine: "vllm",
    engine_precision: "fp8",
    engine_seed: 7,
    requested_context_length: 8192,
    requested_gpu_ids: [1],
    chat_template_override: "{{ messages }}",
    requires_trust_remote_code: true,
  };
  assert.equal("engine" in chatBaseLoad(vllm), false);
  assert.equal("chat_template_override" in chatBaseLoad(vllm), false);
  assert.equal(
    chatResidentLoad(vllm).chat_template_override,
    "{{ messages }}",
  );
  const restored = chatRestoreLoad(vllm);
  assert.equal(restored.engine, "vllm");
  assert.equal(restored.engine_precision, "fp8");
  assert.equal(restored.engine_seed, 7);
  assert.equal(restored.load_in_4bit, false);
  assert.equal(restored.max_seq_length, 8192);
  assert.deepEqual(restored.gpu_ids, [1]);
  assert.equal(restored.chat_template_override, "{{ messages }}");
  assert.equal(restored.trust_remote_code, true);

  const npu = chatRestoreLoad({
    active_model: "qwen3-0.6b-FLM",
    model_identifier: "lemonade:qwen3-0.6b-FLM",
    is_npu: true,
    npu_power_mode: "turbo",
  });
  assert.equal(npu.model_path, "lemonade:qwen3-0.6b-FLM");
  assert.equal(npu.npu_power_mode, "turbo");
});
