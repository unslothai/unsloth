// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";

import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
const { store, fireWindowEvent } = installLocalStorageFake();
const { getHfToken, hydrateHfTokenFromBackend, useHfTokenStore } = await import(
  "../src/features/hub/stores/hf-token-store.ts"
);

const answer = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });
const refused = () => answer(503, { detail: "not available" });

/** Resolves to whether the store asked to be woken in a minute, and wakes it. */
function minuteTimers(t: TestContext): () => Promise<boolean> {
  const waiting = new Map<number, () => void>();
  const [realSet, realClear] = [globalThis.setTimeout, globalThis.clearTimeout];
  let last = 0;
  t.mock.method(globalThis, "setTimeout", ((run: () => void, ms?: number) => {
    if (ms !== 60_000) return realSet(run, ms);
    last -= 1;
    waiting.set(last, run);
    return last;
  }) as unknown as typeof setTimeout);
  t.mock.method(globalThis, "clearTimeout", ((id: number) => {
    if (!waiting.delete(id)) realClear(id);
  }) as typeof clearTimeout);
  return async () => {
    const deadline = Date.now() + 1000;
    while (waiting.size === 0) {
      if (Date.now() > deadline) return false;
      await new Promise((resolve) => setImmediate(resolve));
    }
    assert.equal(waiting.size, 1);
    const [[id, run]] = waiting;
    waiting.delete(id);
    run();
    return true;
  };
}

async function signedInWithoutToken(t: TestContext): Promise<void> {
  store.set("unsloth_auth_token", "session-token");
  t.mock.method(globalThis, "fetch", async () => answer(200, { token: null, has_token: false }));
  await hydrateHfTokenFromBackend();
}

test("a saved token that Studio cannot read yet arrives without a reload", async (t) => {
  await signedInWithoutToken(t);
  let reads = 0;
  t.mock.method(globalThis, "fetch", async () => {
    reads += 1;
    return reads < 3 ? refused() : answer(200, { token: "hf_server", has_token: true });
  });
  const minute = minuteTimers(t);
  await assert.rejects(hydrateHfTokenFromBackend(), /not available/);
  while (await minute());
  assert.equal(reads, 3);
  assert.equal(getHfToken(), "hf_server");
});

for (const [stop, asked] of [
  ["the 15th time", 16],
  ["a typed token", 1],
  ["a token typed during a read", 1],
  ["signing out", 1],
] as const) {
  test(`the saved token is not asked for again after ${stop}`, async (t) => {
    await signedInWithoutToken(t);
    const type = () => useHfTokenStore.getState().setToken("hf_typed");
    let reads = 0;
    t.mock.method(globalThis, "fetch", async (_url: unknown, init?: RequestInit) => {
      if ((init?.method ?? "GET") === "GET") {
        reads += 1;
        if (stop === "a token typed during a read") type();
      }
      return refused();
    });
    const minute = minuteTimers(t);
    await assert.rejects(hydrateHfTokenFromBackend(), /not available/);
    if (stop === "a typed token") type();
    if (stop === "signing out") assert.ok(fireWindowEvent("unsloth:auth-session-cleared", {}) > 0);
    while (await minute());
    assert.equal(reads, asked);
  });
}
