// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  jsonEqual,
  shareRows,
} from "../src/features/hub/inventory/share-rows.ts";

const row = (id: string, size = 1, extra: Record<string, unknown> = {}) => ({
  repo_id: id,
  size_bytes: size,
  capabilities: { can_chat: true, tags: ["a", "b"] },
  last_modified: null,
  ...extra,
});

test("a refresh that finds the same rows keeps the old array", () => {
  const prev = [row("a"), row("b")];
  const next = JSON.parse(JSON.stringify(prev)) as typeof prev;
  assert.equal(shareRows(prev, next), prev);
});

test("a changed row is new and every unchanged one is reused", () => {
  const prev = [row("a"), row("b", 1), row("c")];
  const next = [row("a"), row("b", 2), row("c")];
  const shared = shareRows(prev, next);
  assert.notEqual(shared, prev);
  assert.deepEqual(shared, next);
  assert.equal(shared[0], prev[0]);
  assert.equal(shared[1], next[1]);
  assert.equal(shared[2], prev[2]);
});

test("added, removed and reordered rows are a change", () => {
  const prev = [row("a"), row("b")];
  assert.deepEqual(shareRows(prev, [row("a"), row("b"), row("c")]), [
    row("a"),
    row("b"),
    row("c"),
  ]);
  assert.deepEqual(shareRows(prev, [row("a")]), [row("a")]);
  const swapped = shareRows(prev, [row("b"), row("a")]);
  assert.notEqual(swapped, prev);
  assert.deepEqual(swapped, [row("b"), row("a")]);
});

test("values compare as parsed JSON: nested arrays in order, null against a missing key", () => {
  assert.ok(jsonEqual({ a: [1, { b: null }] }, { a: [1, { b: null }] }));
  assert.ok(!jsonEqual({ a: [1, 2] }, { a: [2, 1] }));
  assert.ok(!jsonEqual({ a: null }, {}));
  assert.ok(!jsonEqual({ a: [] }, { a: {} }));
  assert.ok(!jsonEqual({ a: 1 }, { a: "1" }));
});
