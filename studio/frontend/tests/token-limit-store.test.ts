// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";
import { setAuthFetchHandler } from "./helpers/store-stubs/auth.ts";

registerStoreStubResolver();
const { fireWindowEvent, store } = installLocalStorageFake();
const { changeTokenLimit, refreshTokenLimit, watchTokenLimit } = await import(
  "../src/features/token-limit/store.ts"
);

test("profile, sidebar and chat share a poller only while enabled", async (t) => {
  const timers = new Map<number, () => void>();
  let id = 0;
  Object.assign(window, {
    setInterval(fn: () => void) {
      timers.set(++id, fn);
      return id;
    },
    clearInterval: (key: number) => timers.delete(key),
  });
  let calls = 0;
  let enabled = false;
  setAuthFetchHandler(() => {
    calls++;
    return Response.json({ enabled });
  });
  const closeProfile = watchTokenLimit();
  const closeChat = watchTokenLimit();
  t.after(() => setAuthFetchHandler(null));
  await setImmediate();
  assert.equal(fireWindowEvent("focus", {}), 0);
  assert.equal(calls, 1);
  assert.equal(timers.size, 0);

  enabled = true;
  fireWindowEvent("storage", { key: "unsloth_token_limit_changed" });
  await setImmediate();
  assert.equal(calls, 2);
  assert.equal(timers.size, 1);
  closeProfile();
  assert.equal(timers.size, 1);

  let finish!: (response: Response) => void;
  const slow = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  setAuthFetchHandler((_, init) =>
    init?.method === "GET" ? slow : Response.json({ enabled: false }),
  );
  const read = refreshTokenLimit();
  await changeTokenLimit({ enabled: false });
  assert.ok(store.has("unsloth_token_limit_changed"));
  finish(Response.json({ enabled: true }));
  await read;
  assert.equal(timers.size, 0, "an older read must not undo a save");
  assert.equal(fireWindowEvent("focus", {}), 0);
  closeChat();
  assert.equal(
    fireWindowEvent("storage", { key: "unsloth_token_limit_changed" }),
    0,
  );
});
