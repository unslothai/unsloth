// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./bundler-resolver.mjs", import.meta.url);
const { columnCount } = await import("../src/features/create/wall-layout.ts");

test("a very wide wall gets more columns, never larger pictures without end", () => {
  assert.equal(columnCount(260, 260, 1112), 4);
  assert.equal(columnCount(260, 260, 1640), 4);
  const wide = [2280, 3160, 4840].map((width) => columnCount(260, 260, width));
  assert.deepEqual(wide, [...wide].sort((a, b) => a - b));
  for (const width of [2280, 3160, 4840]) assert.ok(width / columnCount(260, 260, width) < 500);
});

test("a phone's wall keeps two columns", () => {
  assert.equal(columnCount(260, 260, 288), 2);
  assert.equal(columnCount(260, 260, 398), 2);
});
