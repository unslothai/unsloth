// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as events from "../src/features/auth/session-events.ts";
import { isRuntimeId } from "../src/features/settings/api/llama-runtime-payload.ts";

const A = "00000000-0000-4000-8000-000000000001";
const B = "00000000-0000-4000-8000-000000000002";
const r1 = "a".repeat(64);
const r2 = "b".repeat(64);
type Module = typeof import("../src/features/model-picker/api/llama-flags.ts");

function fixture() {
  let epoch = 0;
  const revisions = new Map([
    [A, r1],
    [B, r2],
  ]);
  const calls: string[] = [];
  let wrongRevision = false;
  let pending: (() => Promise<void>) | null = null;
  const module = loadWithStubs<Module>(
    new URL("../src/features/model-picker/api/llama-flags.ts", import.meta.url),
    {
      "@/features/auth": {
        getAuthSessionEpoch: () => epoch,
        authFetch: async (path: string) => {
          calls.push(path);
          const url = new URL(path, "http://test");
          const id = url.searchParams.get("llama_runtime_id");
          const revision = id ? revisions.get(id) : undefined;
          if (pending) await pending();
          return Response.json({
            llama_runtime_id: id,
            llama_runtime_revision: wrongRevision ? r2 : revision,
            flags: {
              [id === A ? "--a" : id === B ? "--b" : "--stock"]: "available",
            },
            managed: ["--port"],
            probe_ok: true,
            default_parallel_slots: id === A ? 1 : 4,
            parallel_slots_clamped: id === A,
          });
        },
      },
      "@/features/settings/api/llama-runtime-profiles": {
        RUNTIME_PROFILES_CHANGED: "unsloth-runtime-profiles-changed",
        loadRuntimeInfo: async (id: string) => ({
          id,
          revision: revisions.get(id),
          availability: "registered",
        }),
      },
      "@/features/auth/session-events": events,
      "@/features/settings/api/llama-runtime-payload": { isRuntimeId },
    },
  );
  return {
    module,
    revisions,
    calls,
    switchAccount: () => {
      epoch += 1;
    },
    wrongReply: () => {
      wrongRevision = true;
    },
    pause: (wait: () => Promise<void>) => {
      pending = wait;
    },
  };
}

test("named profiles use their own flags and slots, never stock or shared cached catalog", async () => {
  const f = fixture();
  const a = await f.module.loadLlamaFlagCatalog(A, r1);
  const b = await f.module.loadLlamaFlagCatalog(B, r2);
  const stock = await f.module.loadLlamaFlagCatalog();
  assert.deepEqual(Object.keys(a?.flags ?? {}), ["--a"]);
  assert.deepEqual(Object.keys(b?.flags ?? {}), ["--b"]);
  assert.deepEqual(Object.keys(stock?.flags ?? {}), ["--stock"]);
  assert.equal(a?.defaultParallelSlots, 1);
  assert.equal(a?.parallelSlotsClamped, true);
  assert.equal(b?.defaultParallelSlots, 4);
  assert.equal(await f.module.loadLlamaFlagCatalog(A, r1), a);
  assert.equal(f.calls.filter((path) => path.includes(A)).length, 1);
});

test("updated or stale exact revisions cannot reuse flags from older builds", async () => {
  const f = fixture();
  const old = await f.module.loadLlamaFlagCatalog(A, r1);
  f.revisions.set(A, r2);
  assert.equal(await f.module.loadLlamaFlagCatalog(A, r1), null);
  const fresh = await f.module.loadLlamaFlagCatalog(A, r2);
  assert.notEqual(fresh, old);
  f.module.invalidateLlamaFlagCatalog();
  assert.notEqual(await f.module.loadLlamaFlagCatalog(A, r2), fresh);
});

test("wrong named reply is rejected; managed only never probes selected runtime", async () => {
  const f = fixture();
  f.wrongReply();
  assert.equal(await f.module.loadLlamaFlagCatalog(A, r1), null);
  const managed = await f.module.loadManagedLlamaFlags();
  assert.ok(managed?.managed.has("--port"));
  assert.ok(f.calls.includes("/api/inference/llama-flags?managed_only=true"));
  assert.equal(f.calls.length, 2);
});

test("named requests single-flight per revision; account changes cancel old replies and cache", async () => {
  const f = fixture();
  let release!: () => void;
  const blocked = new Promise<void>((resolve) => {
    release = resolve;
  });
  f.pause(() => blocked);
  const first = f.module.loadLlamaFlagCatalog(A, r1);
  const second = f.module.loadLlamaFlagCatalog(A, r1);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(f.calls.length, 1);
  f.switchAccount();
  release();
  assert.equal(await first, null);
  assert.equal(await second, null);
  const fresh = await f.module.loadLlamaFlagCatalog(A, r1);
  assert.ok(fresh);
  f.switchAccount();
  assert.notEqual(await f.module.loadLlamaFlagCatalog(A, r1), fresh);
});

test("invalidation mid-probe discards the previous native build even within the same account", async () => {
  const f = fixture();
  let release!: () => void;
  const blocked = new Promise<void>((resolve) => {
    release = resolve;
  });
  f.pause(() => blocked);
  const first = f.module.loadLlamaFlagCatalog(A, r1);
  await new Promise((resolve) => setImmediate(resolve));
  f.module.invalidateLlamaFlagCatalog();
  release();
  assert.equal(await first, null);
  assert.ok(await f.module.loadLlamaFlagCatalog(A, r1));
  assert.equal(f.calls.length, 2);
});
