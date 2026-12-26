// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { lastSeedOf } from "../src/features/images/lib/seed-controls.ts";
import { createFinishedImageWatch, createGalleryIdleRefresh } from "../src/features/images/lib/gallery-idle-refresh.ts";

test("a pending POST refreshes once when generation goes idle, never on startup idle", () => {
  let calls = 0;
  const { poll } = createGalleryIdleRefresh(() => calls++);
  poll(false);
  poll(true);
  poll(true);
  assert.equal(calls, 0);
  poll(false);
  poll(false);
  assert.equal(calls, 1);
});

test("activity from a previous POST does not arm the next run", () => {
  let calls = 0;
  const refresh = () => calls++;
  createGalleryIdleRefresh(refresh).poll(true);
  const next = createGalleryIdleRefresh(refresh);
  next.poll(false);
  assert.equal(calls, 0);
  next.poll(true);
  next.poll(false);
  assert.equal(calls, 1);
});

test("a delayed response keeps only batch results still eligible for display and selection", () => {
  const pending = createGalleryIdleRefresh(() => {});
  const images = [{ id: "archived" }, { id: "kept" }, { id: "deleted" }];
  pending.poll(true);
  pending.poll(false);
  pending.remove("archived", images[0]);
  pending.remove("deleted");
  assert.deepEqual(pending.remaining(images), [images[1]]);
  assert.deepEqual(pending.available(images), images.slice(0, 2));
  assert.deepEqual(pending.archived(), [images[0]]);
  assert.deepEqual(pending.remaining([images[0]]), []);
  assert.deepEqual(createGalleryIdleRefresh(() => {}).remaining(images), images);
});

test("removing the only visible image preserves the completed run's seed", () => {
  const pending = createGalleryIdleRefresh(() => {});
  const images = [{ id: "archived", seed: 12, created_at: 1 }];
  pending.remove("archived", images[0]);
  assert.deepEqual(pending.remaining(images), []);
  assert.equal(lastSeedOf(images), 12);
});

test("lost-response recovery remembers activity even after the gallery goes idle", () => {
  const pending = createGalleryIdleRefresh(() => {});
  pending.poll(false);
  assert.equal(pending.sawActive, false);
  pending.poll(true);
  pending.poll(false);
  pending.poll(false);
  assert.equal(pending.sawActive, true);
});

test("each newly finished image of a batch refreshes once and names the first one", () => {
  const shown: string[] = [];
  const watch = createFinishedImageWatch((first) => shown.push(first));
  watch(undefined); // an older backend
  watch([]);
  watch(["a"]);
  watch(["a"]);
  watch(["a", "b", "c"]);
  watch([]); // the last image is being saved
  watch(["a", "b", "c"]);
  assert.deepEqual(shown, ["a", "a"]);
  // "Runs": the next batch starts its own list.
  watch(["d"]);
  assert.deepEqual(shown, ["a", "a", "d"]);
});
