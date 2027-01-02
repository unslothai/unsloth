// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createPreviewScheduler } from "../src/lib/hover-preview.ts";

const DELAY = 8;
const wait = (ms = DELAY * 3) =>
  new Promise((resolve) => setTimeout(resolve, ms));

function track() {
  const applied: string[] = [];
  let reverts = 0;
  const scheduler = createPreviewScheduler<string>({
    delay: DELAY,
    apply: (value) => applied.push(value),
    revert: () => {
      reverts++;
    },
  });
  return { scheduler, applied, reverts: () => reverts };
}

test("preview applies once after the delay", async () => {
  const { scheduler, applied } = track();
  scheduler.preview("a");
  assert.deepEqual(applied, []);
  await wait();
  assert.deepEqual(applied, ["a"]);
});

test("moving to another value before the delay applies only the last", async () => {
  const { scheduler, applied } = track();
  scheduler.preview("a");
  scheduler.preview("b");
  await wait();
  assert.deepEqual(applied, ["b"]);
});

test("leaving before the delay applies nothing", async () => {
  const { scheduler, applied } = track();
  scheduler.preview("a");
  scheduler.revert();
  await wait();
  assert.deepEqual(applied, []);
});

test("leaving after the delay puts the committed look back", async () => {
  const { scheduler, applied, reverts } = track();
  scheduler.preview("a");
  await wait();
  scheduler.revert();
  await wait();
  assert.deepEqual(applied, ["a"]);
  assert.equal(reverts(), 1);
});

test("moving to another value cancels the pending revert", async () => {
  const { scheduler, applied, reverts } = track();
  scheduler.preview("a");
  await wait();
  scheduler.revert();
  scheduler.preview("b");
  await wait();
  assert.deepEqual(applied, ["a", "b"]);
  assert.equal(reverts(), 0);
});

test("a leave from the previous item does not cancel a newer preview", async () => {
  const { scheduler, applied, reverts } = track();
  scheduler.preview("a");
  await wait();
  scheduler.preview("b");
  scheduler.leave("a");
  await wait();
  assert.deepEqual(applied, ["a", "b"]);
  assert.equal(reverts(), 0);
});

test("a leave from the same item before its preview appears cancels it", async () => {
  const { scheduler, applied } = track();
  scheduler.preview("a");
  scheduler.leave("a");
  await wait();
  assert.deepEqual(applied, []);
});

test("a hard revert cancels a pending preview", async () => {
  const { scheduler, applied, reverts } = track();
  scheduler.preview("a");
  await wait();
  scheduler.preview("b");
  scheduler.revert(true);
  await wait();
  assert.deepEqual(applied, ["a"]);
  assert.equal(reverts(), 1);
});

test("commit keeps the look and never reverts", async () => {
  const { scheduler, applied, reverts } = track();
  scheduler.preview("a");
  await wait();
  scheduler.commit();
  await wait();
  assert.deepEqual(applied, ["a"]);
  assert.equal(reverts(), 0);
});

test("dispose reverts an applied preview now", async () => {
  const { scheduler, applied, reverts } = track();
  scheduler.preview("a");
  await wait();
  scheduler.dispose();
  assert.deepEqual(applied, ["a"]);
  assert.equal(reverts(), 1);
});
