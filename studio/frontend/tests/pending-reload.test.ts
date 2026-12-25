// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { reloadChanges } from "../src/lib/pending-reload.ts";

test("only a setting that loading again would change asks for Reapply", () => {
  const applied = { speed: "auto", quant: "auto" };
  assert.equal(reloadChanges(applied, applied), false);
  assert.equal(reloadChanges(applied, { ...applied, speed: "fast" }), true);
  // Restore names the precision auto had already chosen.
  assert.equal(reloadChanges(applied, { ...applied, quant: "none" }, { quant: "none" }), false);
  assert.equal(reloadChanges(applied, { ...applied, quant: "fp8" }, { quant: "none" }), true);
  assert.equal(reloadChanges({ quant: "fp8" }, { quant: "auto" }, { quant: "fp8" }), true);
});
