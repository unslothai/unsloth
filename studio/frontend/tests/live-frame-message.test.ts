// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { PROGRESS_MAX_BYTES, progressBytes, readFrameMessage } from "../src/features/chat/live/frame-message.ts";

const BUILT = {
  added: 10,
  lines: 5,
  missing: [{ name: "lodash", address: "https://cdn.jsdelivr.net/npm/lodash@4/lodash.min.js" }],
};
const read = (event: string, fields: object = {}, built = BUILT) =>
  readFrameMessage({ type: "unsloth:live-event", event, ...fields }, built);

test("only what is agreed on counts as a message", () => {
  assert.deepEqual([read("loaded", { more: 1 }), read("alive")], [{ event: "loaded" }, { event: "alive" }]);
  assert.equal(read("anything"), null);
  for (const junk of [null, "text", 7, [], {}, { event: "loaded" }, { type: "unsloth:live-page", event: "loaded" }]) {
    assert.equal(readFrameMessage(junk, BUILT), null);
  }
});

test("a height is a whole number up to 100,000", () => {
  for (const height of [0, 40, 100_000]) assert.deepEqual(read("height", { height }), { event: "height", height });
  for (const height of [-1, 0.5, 100_001, Number.NaN, Number.POSITIVE_INFINITY, "40", null, undefined]) {
    assert.equal(read("height", { height }), null, String(height));
  }
});

test("a ground follows the theme only if the page says so", () => {
  const ground = { event: "ground", color: "#f5f5f5" };
  assert.deepEqual(read("ground", { color: "#f5f5f5", themed: true }), { ...ground, themed: true });
  for (const themed of [undefined, false, "yes"]) assert.deepEqual(read("ground", { color: "#f5f5f5", themed }), { ...ground, themed: false });
});

test("progress is a map of texts, at most 20 KB as the server measures it", () => {
  const data = { best: "7", "": "" };
  assert.deepEqual(read("storage", { data }), { event: "storage", data });
  for (const junk of [null, [], "text", { best: 7 }, { best: null }, undefined]) {
    assert.equal(read("storage", { data: junk }), null, JSON.stringify(junk));
  }
  const fits = { a: "é".repeat((PROGRESS_MAX_BYTES - 8) / 2) };
  assert.equal(progressBytes(fits), PROGRESS_MAX_BYTES);
  assert.ok(read("storage", { data: fits }));
  assert.equal(read("storage", { data: { a: `${fits.a}x` } }), null);
});
