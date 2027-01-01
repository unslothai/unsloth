// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { keepSame } from "../src/lib/keep-same.ts";

test("a reread keeps the old value only when nothing in it changed", () => {
  const prev = [{ name: "set", count: 2 }];
  assert.equal(keepSame(prev, [{ name: "set", count: 2 }]), prev);
  const next = [{ name: "set", count: 3 }];
  assert.equal(keepSame(prev, next), next);
  assert.equal(keepSame<typeof prev | null>(null, prev), prev);
});
