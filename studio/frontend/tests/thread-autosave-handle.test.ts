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

// --- Reply-save methods (preserved from the inline handle upstream added) ---

test("saveReply invokes every registered reply saver", async () => {
  const calls: string[] = [];
  const off1 = ThreadAutosaveHandle.registerReplySave((threadId) => {
    calls.push(`a:${threadId}`);
  });
  const off2 = ThreadAutosaveHandle.registerReplySave((threadId) => {
    calls.push(`b:${threadId}`);
  });
  await ThreadAutosaveHandle.saveReply("t-reply");
  assert.deepEqual(calls.sort(), ["a:t-reply", "b:t-reply"]);
  off1();
  off2();
});

test("saveReply is a no-op for an undefined threadId", async () => {
  let called = false;
  const off = ThreadAutosaveHandle.registerReplySave(() => {
    called = true;
  });
  await ThreadAutosaveHandle.saveReply(undefined);
  assert.equal(called, false, "must not invoke savers without a threadId");
  off();
});

test("unsubscribing a reply saver removes it", async () => {
  const calls: string[] = [];
  const off = ThreadAutosaveHandle.registerReplySave((threadId) => {
    calls.push(threadId);
  });
  off();
  await ThreadAutosaveHandle.saveReply("t-gone");
  assert.deepEqual(calls, [], "an unsubscribed saver must not run");
});

// --- Admission-race integration: the actual fix ---
// A queued save must be awaited before the run-creation path proceeds, so
// create_run never sees a non-persisted userMessageId.

test("the run-creation wait does not resolve until a queued save settles", async () => {
  const save = deferred();
  ThreadAutosaveHandle.registerSave("t-race", save.promise);

  let proceeded = false;
  const waiting = ThreadAutosaveHandle.awaitPendingSaves("t-race", 1000).then(() => {
    proceeded = true;
  });

  await tick();
  assert.equal(proceeded, false, "must not proceed while the save is pending");

  save.resolve();
  await waiting;
  assert.equal(proceeded, true, "proceeds once the save settles");
});

test("the run-creation wait proceeds on budget even if a save hangs", async () => {
  const hang = deferred();
  ThreadAutosaveHandle.registerSave("t-hang", hang.promise);
  const start = Date.now();
  await ThreadAutosaveHandle.awaitPendingSaves("t-hang", 50);
  assert.ok(Date.now() - start < 500, "must proceed on budget expiry, not hang");
});
