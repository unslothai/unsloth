// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { useApiMonitorOverlayStore } from "../src/features/api-monitor/overlay-store.ts";

const panel = () => useApiMonitorOverlayStore.getState();

test("a closed panel ignores traffic until automatic opening is turned back on", () => {
  panel().openForTraffic();
  assert.equal(panel().isOpen, true);
  panel().close();
  panel().openForTraffic();
  assert.equal(panel().isOpen, false);
  panel().setAutoOpen(true);
  panel().openForTraffic();
  assert.equal(panel().isOpen, true);
});
