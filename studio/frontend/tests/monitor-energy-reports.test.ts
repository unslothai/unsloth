// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { reportReader } from "../src/features/monitor/energy-reports.ts";

test("slow reports finish, coalesce changes and stop on unmount", async (t) => {
  const doc = Object.assign(new EventTarget(), { hidden: false });
  let interval: (() => void) | undefined;
  const win = {
    setInterval(callback: () => void, delay: number) {
      assert.equal(delay, 30_000);
      interval = callback;
      return 1;
    },
    clearInterval(id: number) {
      assert.equal(id, 1);
      interval = undefined;
    },
  };
  Object.assign(globalThis, { document: doc, window: win });
  t.after(() => {
    Reflect.deleteProperty(globalThis, "window");
    Reflect.deleteProperty(globalThis, "document");
  });
  const calls: number[] = [];
  const completed: number[] = [];
  let release!: () => void;
  let inflight!: AbortSignal;
  const reader = reportReader<number>(async (id, signal) => {
    calls.push(id);
    inflight = signal;
    await new Promise<void>((resolve) => {
      release = resolve;
    });
    if (!signal.aborted) completed.push(id);
  }, true);
  const first = reader.update(1);
  await reader.update(2);
  await reader.update(3);
  interval?.();
  assert.deepEqual(calls, [1]);
  assert.equal(inflight.aborted, false);
  release();
  const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
  await flush();
  assert.deepEqual(completed, [1]);
  assert.deepEqual(calls, [1, 3]);
  release();
  await first;
  assert.deepEqual(completed, [1, 3]);
  doc.hidden = true;
  doc.dispatchEvent(new Event("visibilitychange"));
  interval?.();
  assert.equal(calls.length, 2);
  doc.hidden = false;
  doc.dispatchEvent(new Event("visibilitychange"));
  assert.deepEqual(calls, [1, 3, 3]);
  release();
  await flush();
  interval?.();
  await reader.update(4);
  reader.dispose();
  assert.equal(inflight.aborted, true);
  release();
  await flush();
  assert.equal(interval, undefined);
  assert.deepEqual(calls, [1, 3, 3, 3]);
  assert.deepEqual(completed, [1, 3, 3]);
});
