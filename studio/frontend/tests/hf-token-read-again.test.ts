// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
const { store, fireWindowEvent } = installLocalStorageFake();
const { hydrateHfTokenFromBackend, useHfTokenStore } = await import(
  "../src/features/hub/stores/hf-token-store.ts"
);

const answer = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });
const settle = async () => {
  for (let i = 0; i < 50; i += 1) await new Promise((resolve) => setImmediate(resolve));
};

for (const [stop, asked] of [
  ["the 15th time", 16],
  ["a typed token", 1],
  ["a token typed during a read", 1],
  ["signing out", 1],
] as const) {
  test(`the saved token is not asked for again after ${stop}`, async (t) => {
    store.set("unsloth_auth_token", "session-token");
    const type = () => useHfTokenStore.getState().setToken("hf_typed");
    let reads = 0;
    t.mock.method(globalThis, "fetch", async () => answer(200, { token: null, has_token: false }));
    await hydrateHfTokenFromBackend();
    t.mock.method(globalThis, "fetch", async (_url: unknown, init?: RequestInit) => {
      if ((init?.method ?? "GET") === "GET") {
        reads += 1;
        if (stop === "a token typed during a read") type();
      }
      return answer(503, { detail: "not available" });
    });
    t.mock.timers.enable({ apis: ["setTimeout"] });
    await assert.rejects(hydrateHfTokenFromBackend(), /not available/);
    if (stop === "a typed token") type();
    if (stop === "signing out") assert.ok(fireWindowEvent("unsloth:auth-session-cleared", {}) > 0);
    for (let minute = 0; minute < 20; minute += 1) {
      await settle();
      t.mock.timers.tick(60_000);
    }
    await settle();
    assert.equal(reads, asked);
  });
}
