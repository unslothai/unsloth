// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { ThreadAutosaveHandle } from "../src/features/chat/api/thread-autosave-handle.ts";

function deferred<T = void>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

test("awaitPendingSaves waits for every registered save, not just the first", async () => {
  const first = deferred();
  const second = deferred();
  ThreadAutosaveHandle.registerSave("t-1", first.promise);
  ThreadAutosaveHandle.registerSave("t-1", second.promise);

  let settled = false;
  const waiting = ThreadAutosaveHandle.awaitPendingSaves("t-1", 1000).then(() => {
    settled = true;
  });
  first.resolve();
  await tick();
  assert.equal(settled, false, "must not resolve while a later save is pending");
  second.resolve();
  await waiting;
  assert.equal(settled, true);
});

test("awaitPendingSaves returns immediately when nothing is pending", async () => {
  const start = Date.now();
  await ThreadAutosaveHandle.awaitPendingSaves("t-idle", 5000);
  assert.ok(Date.now() - start < 100);
});

test("awaitPendingSaves respects the budget instead of hanging", async () => {
  const never = deferred();
  ThreadAutosaveHandle.registerSave("t-slow", never.promise);
  const start = Date.now();
  await ThreadAutosaveHandle.awaitPendingSaves("t-slow", 50);
  assert.ok(Date.now() - start < 500, "must proceed on budget expiry");
});

test("a rejected save does not reject awaitPendingSaves", async () => {
  const failing = deferred();
  ThreadAutosaveHandle.registerSave("t-fail", failing.promise);
  failing.reject(new Error("autosave boom"));
  await ThreadAutosaveHandle.awaitPendingSaves("t-fail", 1000);
});

test("settled saves are forgotten (no registry leak)", async () => {
  const done = deferred();
  ThreadAutosaveHandle.registerSave("t-clean", done.promise);
  done.resolve();
  await ThreadAutosaveHandle.awaitPendingSaves("t-clean", 1000);
  const start = Date.now();
  await ThreadAutosaveHandle.awaitPendingSaves("t-clean", 5000);
  assert.ok(Date.now() - start < 100);
});

test("back-compat wrappers work when detached from the handle", async () => {
  const { registerFirstSave, awaitFirstSave } = ThreadAutosaveHandle;
  const pending = deferred();
  registerFirstSave("t-detached", pending.promise);
  const waiting = awaitFirstSave("t-detached");
  pending.resolve();
  await waiting;
});

test("awaitFirstSave keeps its short-budget behaviour", async () => {
  const never = deferred();
  ThreadAutosaveHandle.registerFirstSave("t-first", never.promise);
  const start = Date.now();
  await ThreadAutosaveHandle.awaitFirstSave("t-first");
  assert.ok(Date.now() - start >= 200, "waits for the first save up to its budget");
  assert.ok(Date.now() - start < 1000);
});
