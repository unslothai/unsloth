// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { useApiMonitorOverlayStore } from "../src/features/api-monitor/overlay-store.ts";

const panel = () => useApiMonitorOverlayStore.getState();

test("a closed panel ignores later traffic until it is opened by hand", () => {
  panel().openForTraffic();
  assert.equal(panel().isOpen, true);

  panel().close();
  for (let request = 0; request < 3; request += 1) {
    panel().openForTraffic();
    assert.equal(panel().isOpen, false);
  }

  panel().open();
  assert.equal(panel().isOpen, true);
});

test("turning automatic opening back on lifts an earlier close", () => {
  panel().setAutoOpen(false);
  panel().close();
  panel().openForTraffic();
  assert.equal(panel().isOpen, false);

  panel().setAutoOpen(true);
  assert.equal(panel().isOpen, false);
  panel().openForTraffic();
  assert.equal(panel().isOpen, true);
});
