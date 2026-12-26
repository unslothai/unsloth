// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { rereadPendingExtras } from "../src/features/hub/inventory/pending-extras.ts";

const live = () => new AbortController().signal;

test("a complete list is not read again", async () => {
  let reads = 0;
  await rereadPendingExtras({ extras_pending: false }, async () => {
    reads += 1;
    return {};
  }, () => assert.fail(), live(), [0, 0]);
  assert.equal(reads, 0);
});

test("a pending list is read again until its details arrive, once applied", async () => {
  const answers = [{ extras_pending: true, n: 1 }, { extras_pending: false, n: 2 }];
  const applied: number[] = [];
  await rereadPendingExtras(
    { extras_pending: true, n: 0 },
    async () => answers.shift() ?? assert.fail("read too often"),
    (a) => applied.push(a.n),
    live(),
    [0, 0, 0],
  );
  assert.deepEqual(applied, [2]);
});

test("a failed second read keeps the shown list and tries again", async () => {
  let reads = 0;
  let applied = 0;
  await rereadPendingExtras<{ extras_pending?: boolean }>(
    { extras_pending: true },
    async () => {
      reads += 1;
      if (reads === 1) throw new Error("network");
      return {};
    },
    () => {
      applied += 1;
    },
    live(),
    [0, 0],
  );
  assert.equal(reads, 2);
  assert.equal(applied, 1);
});

test("a closed list is not read again", async () => {
  const controller = new AbortController();
  const waiting = rereadPendingExtras({ extras_pending: true }, () => assert.fail(), () => assert.fail(), controller.signal, [60_000]);
  controller.abort();
  await waiting;
});
