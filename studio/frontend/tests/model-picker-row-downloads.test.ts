// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type RowDownload,
  RowDownloadQueue,
  watchRows,
} from "../src/features/model-picker/components/model-selector/row-downloads.ts";

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function harness() {
  const asked: string[] = [];
  const settle = new Map<string, (found: RowDownload | null) => void>();
  let sizes: ReadonlyMap<string, RowDownload> = new Map();
  const queue = new RowDownloadQueue((next) => {
    sizes = next;
  });
  const ask = (id: string) => {
    asked.push(id);
    return new Promise<RowDownload | null>((resolve) => settle.set(id, resolve));
  };
  const answer = async (id: string, found: RowDownload | null) => {
    settle.get(id)?.(found);
    await tick();
  };
  return { queue, asked, ask, answer, sizes: () => sizes };
}

test("only rows in view are asked, two at a time, each once", async () => {
  const { queue, asked, ask, answer, sizes } = harness();
  queue.renew(ask);
  for (const id of ["a", "b", "c", "d"]) queue.show(id);
  assert.deepEqual(asked, ["a", "b"]);
  queue.hide("c");
  await answer("a", { bytes: 5 });
  assert.deepEqual(asked, ["a", "b", "d"], "c left the view before its turn");
  await answer("b", null);
  await answer("d", { bytes: 0 });
  queue.hide("a");
  queue.show("a");
  await tick();
  assert.deepEqual(asked, ["a", "b", "d"]);
  assert.deepEqual([...sizes()], [["a", { bytes: 5 }], ["d", { bytes: 0 }]]);
});

test("changed files ask again and keep the shown size until the answer", async () => {
  const { queue, asked, ask, answer, sizes } = harness();
  queue.renew(ask);
  queue.show("a");
  await answer("a", { bytes: 5 });
  queue.renew(ask);
  assert.deepEqual(asked, ["a", "a"]);
  assert.equal(sizes().get("a")?.bytes, 5);
  await answer("a", { bytes: 0 });
  assert.equal(sizes().get("a")?.bytes, 0);
});

test("an answer to an older question is dropped, and a closed list asks nothing", async () => {
  const { queue, asked, ask, answer, sizes } = harness();
  queue.renew(ask);
  queue.show("a");
  queue.renew(null);
  await answer("a", { bytes: 5 });
  assert.equal(sizes().size, 0);
  queue.show("b");
  assert.deepEqual(asked, ["a"]);
});

test("a model on this computer learns what it has here in other repositories", async () => {
  const { queue, ask, answer, sizes } = harness();
  queue.renew(ask);
  queue.show("a");
  await answer("a", { bytes: 0, here: 14e6 });
  queue.renew(ask);
  await answer("a", { bytes: 0, here: 17.3e9 });
  assert.equal(sizes().get("a")?.here, 17.3e9);
});

test("a row that leaves the list before its turn is not asked", async (t) => {
  const { queue, asked, ask, answer } = harness();
  let seen: (entries: unknown[]) => void = () => {};
  class Observer {
    constructor(callback: typeof seen) {
      seen = callback;
    }
    observe() {}
    unobserve() {}
  }
  const scope = globalThis as { IntersectionObserver?: unknown };
  const before = scope.IntersectionObserver;
  t.after(() => {
    scope.IntersectionObserver = before;
  });
  scope.IntersectionObserver = Observer;
  const rows = watchRows(queue);
  const leave = ["a", "b", "c", "d"].map((id) => {
    const target = { getAttribute: () => id } as unknown as Element;
    const stop = rows?.watch(target);
    seen([{ target, isIntersecting: true }]);
    return stop;
  });
  queue.renew(ask);
  leave[2]?.();
  await answer("a", null);
  assert.deepEqual(asked, ["a", "b", "d"]);
});
