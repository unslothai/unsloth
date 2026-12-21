// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createGalleryIdleRefresh } from "../src/features/images/lib/gallery-idle-refresh.ts";

test("a pending POST refreshes once when generation goes idle, never on startup idle", () => {
  let calls = 0;
  const poll = createGalleryIdleRefresh(() => calls++);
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
  createGalleryIdleRefresh(refresh)(true);
  const next = createGalleryIdleRefresh(refresh);
  next(false);
  assert.equal(calls, 0);
  next(true);
  next(false);
  assert.equal(calls, 1);
});
