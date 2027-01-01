// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { freedBytes } from "../src/features/hub/lib/freed-bytes.ts";

const rows = [{ size_bytes: 300 }, { size_bytes: 70 }, { size_bytes: 9 }];
const shared = [
  { companions: [0, 1], size_bytes: 5000 },
  { companions: [0, 1, 2], size_bytes: 40 },
];
const freed = (...at: number[]) => freedBytes(rows, shared, (row) => at.includes(row));

test("a shared file is freed once, with the last asset that uses it", () => {
  assert.equal(freed(), 0);
  assert.equal(freed(0), 300);
  assert.equal(freed(1), 70);
  assert.equal(freed(0, 1), 5370);
  assert.equal(freed(0, 2), 309);
  assert.equal(freed(0, 1, 2), 5419);
});

test("a server that names no shared files is summed row by row", () => {
  assert.equal(freedBytes(rows, undefined, () => true), 379);
});
