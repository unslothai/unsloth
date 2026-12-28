// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Queue from "../src/features/audio/hooks/use-run-queue.ts";
import { open, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const SIGNED_OUT = "signed-out";
const page = new EventTarget();
(globalThis as { window?: unknown }).window = page;

const toasts: string[] = [];

const { MOST_WAITING, useRunQueue, useRunQueueStore } = loadWithStubs<typeof Queue>(
  new URL("../src/features/audio/hooks/use-run-queue.ts", import.meta.url),
  {
    zustand: { create: zustandCreate },
    react,
    "@/features/auth/session-events": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT },
    "@/lib/toast": { toast: { info: (said: string) => void toasts.push(said) } },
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

test("a model picked meanwhile opens when the clips it waited for are dropped", async () => {
  const page = { busy: "generating" as string | null, model: "kokoro" as string | null };
  const calls: string[] = [];
  const view = open(() => {
    useRunQueue({
      run: async (job) => void calls.push(`run ${job.title}`),
      busy: page.busy as never,
      busyRef: { current: page.busy as never },
      model: page.model,
      onDropped: () => calls.push("open the picked model"),
    });
    return null;
  });
  queue().add({ ...run("a", "kokoro"), job: { title: "a", model: "kokoro" } as never });
  await view.settle();
  assert.deepEqual(calls, []);
  // The model went away with the clip that was being made.
  page.model = null;
  page.busy = null;
  await view.settle();
  assert.deepEqual(calls, ["open the picked model"]);
  assert.deepEqual(toasts, ["A waiting clip was not made"]);
  assert.deepEqual(ids(), []);
});
