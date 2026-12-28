// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as zustand from "zustand";
import type * as Queue from "../src/features/audio/hooks/use-run-queue.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const SIGNED_OUT = "signed-out";
const page = new EventTarget();
(globalThis as { window?: unknown }).window = page;

const { MOST_WAITING, useRunQueueStore } = loadWithStubs<typeof Queue>(
  new URL("../src/features/audio/hooks/use-run-queue.ts", import.meta.url),
  {
    zustand,
    react: {},
    "@/features/auth/session-events": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT },
    "@/lib/toast": {},
  },
);
const queue = useRunQueueStore.getState;
const run = (id: string, model?: string | null) =>
  ({ id, title: id, workflow: "speak", job: { model } }) as Queue.QueuedRun;
const ids = () => queue().waiting.map(({ id }) => id);

test("a full queue says no and keeps what it has", () => {
  for (let i = 0; i < MOST_WAITING; i += 1) assert.equal(queue().add(run(`${i}`)), true);
  assert.equal(queue().add(run("one more")), false);
  assert.equal(queue().waiting.length, MOST_WAITING);
  assert.equal(ids().at(-1), `${MOST_WAITING - 1}`);
  queue().clear();
});

test("clips asked of a model that is gone are dropped, not sent to the next one", () => {
  for (const one of [run("a", "kokoro"), run("b"), run("c", "orpheus")]) queue().add(one);
  const first = queue().take("orpheus");
  assert.equal(first.next?.id, "b");
  assert.equal(first.lost, 1);
  assert.deepEqual(ids(), ["c"]);
  assert.deepEqual(queue().take(null), { next: null, lost: 1 });
  queue().add(run("d", "kokoro"));
  assert.equal(queue().take(undefined).next?.id, "d");
});

test("signing out empties the queue", () => {
  queue().add(run("a", "kokoro"));
  page.dispatchEvent(new Event(SIGNED_OUT));
  assert.deepEqual(ids(), []);
});
