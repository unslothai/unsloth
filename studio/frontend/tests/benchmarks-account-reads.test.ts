// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as transition from "../src/lib/account-transition.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const marker = transition.BROWSER_ACCOUNT_KEY;
const fence = transition.BROWSER_ACCOUNT_FENCE_KEY;
const validate = "/api/inference/validate";

function page(desktop = false) {
  const { store } = installLocalStorageFake();
  store.set(marker, "alice");
  store.set("access", "alice-first");
  transition.installAccountTransitionListener();
  const { authFetch } = loadWithStubs<typeof import("../src/features/auth/api.ts")>(
    new URL("../src/features/auth/api.ts", import.meta.url),
    {
      "@/lib/account-transition": transition,
      "@/lib/api-base": { apiUrl: (path: string) => path, isTauri: desktop, getApiPort: () => null },
      "./session": {
        getAuthToken: () => store.get("access"),
        getRefreshToken: () => "refresh", getAuthSessionMark: () => null,
        mustChangePassword: () => false, setMustChangePassword() {},
        storeAuthTokens: (token: string) => store.set("access", token),
      },
    },
  );
  return { store, authFetch };
}

test("a queued benchmark settings read stays with its page before peer events arrive", async (t) => {
  const { store, authFetch } = page();
  const policy = loadWithStubs<typeof import("../src/features/benchmarks/lib/benchmark-account.ts")>(
    new URL("../src/features/benchmarks/lib/benchmark-account.ts", import.meta.url),
    {
      "@/features/auth": { authFetch, hasAuthToken: () => true },
      "@/lib/account-transition": transition,
    },
  );
  const sent: string[] = [];
  t.mock.method(globalThis, "fetch", async (_path: string, init: RequestInit) => {
    sent.push(new Headers(init.headers).get("Authorization") ?? "");
    return Response.json({});
  });
  // An upgrade from a legacy marker and a token rotation are still the same user.
  store.set(marker, "account:a1:alice");
  store.set("access", "alice-next");
  await authFetch(validate);
  await policy.benchmarkFetch("/api/benchmarks/llama-bench/status");
  policy.benchmarkStorage.setItem("test", "original");
  assert.equal(store.get("test:a1"), "original");
  const queued = Promise.resolve().then(() =>
    authFetch("/api/settings/openai-auto-switch/overrides?model_id=alice-model"),
  );
  store.set(fence, "account:b1:alice");
  store.set("access", "new-account");
  await assert.rejects(queued, /switching accounts/);
  store.set(marker, "account:b1:alice");
  store.delete(fence);
  await assert.rejects(authFetch("/api/skills?project_id=alice-project"), /switching accounts/);
  await assert.rejects(policy.benchmarkFetch("/api/benchmarks/llama-bench/status"), /account changed/);
  policy.benchmarkStorage.setItem("test", "late");
  assert.equal(store.has("test:b1"), false);
  assert.deepEqual(sent, ["Bearer alice-next", "Bearer alice-next"]);
});

for (const via of ["401", "Desktop"]) {
  test("a model metadata request cannot follow an account switch during " + via, async (t) => {
    const { store, authFetch } = page(via === "Desktop");
    let calls = 0;
    t.mock.method(globalThis, "fetch", async (path: string) => {
      calls++;
      assert.equal(path, validate);
      await Promise.resolve();
      store.set(marker, "account:b1:bob");
      store.set("access", "bob");
      if (via === "Desktop") throw new TypeError("network interrupted");
      return new Response(null, { status: 401 });
    });
    await assert.rejects(authFetch(validate, {
      method: "POST", body: JSON.stringify({ model_path: "alice-model" }),
    }));
    assert.equal(calls, 1);
  });
}

test("benchmark persistence and sends follow a one-way account ID upgrade", async (t) => {
  const { store, authFetch } = page();
  const policy = loadWithStubs<typeof import("../src/features/benchmarks/lib/benchmark-account.ts")>(
    new URL("../src/features/benchmarks/lib/benchmark-account.ts", import.meta.url),
    {
      "@/features/auth": { authFetch, hasAuthToken: () => store.has("access") },
      "@/lib/account-transition": transition,
    },
  );
  let sent = 0;
  t.mock.method(globalThis, "fetch", async () => {
    sent++;
    return Response.json({});
  });
  const setup = "unsloth_benchmark_setup";
  assert.equal(policy.benchmarkAccountActive(), true);
  store.set(marker, "account:a1:alice");
  await policy.benchmarkFetch(validate);
  policy.benchmarkStorage.setItem(setup, "new settings");
  assert.equal(store.get(setup + ":a1"), "new settings");
  assert.equal(store.has(setup + ":alice"), false);
  for (const next of ["alice", null, "account:a2:alice", "account:b1:bob"]) {
    if (next === null) store.delete(marker);
    else store.set(marker, next);
    await assert.rejects(policy.benchmarkFetch(validate), /benchmark account changed/);
    await assert.rejects(authFetch(validate), /switching accounts/);
    policy.benchmarkStorage.setItem(setup, "late settings");
    assert.equal(policy.benchmarkStorage.getItem(setup), null);
  }
  assert.deepEqual([...store].filter(([key]) => key.startsWith(setup)), [[setup + ":a1", "new settings"]]);
  assert.equal(sent, 1);
});

test("a peer upgrade pins the ID before the first queued lookup", () => {
  const { store, fireWindowEvent } = installLocalStorageFake();
  store.set(marker, "alice");
  transition.installAccountTransitionListener();
  store.set(marker, "account:a1:alice");
  fireWindowEvent("storage", { key: marker, oldValue: "alice", newValue: store.get(marker) });
  store.set(marker, "account:a2:alice");
  assert.equal(transition.accountTransitionPending(true), true);
});
