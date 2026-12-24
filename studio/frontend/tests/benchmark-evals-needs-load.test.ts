// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { pickNeedsLoad } from "../src/features/benchmark/lib/needs-load.ts";

const loaded = { model: "unsloth/Qwen3-0.6B-GGUF", variant: "Q4_K_M" };

test("another quant of the loaded repo is a new load", () => {
  assert.equal(pickNeedsLoad({ ...loaded, variant: "Q8_0" }, loaded), true);
  assert.equal(pickNeedsLoad({ ...loaded, variant: "q4_k_m" }, loaded), false);
  // A local file names no quant.
  assert.equal(pickNeedsLoad({ ...loaded, variant: undefined }, loaded), false);
});

test("another model loads and an empty pick does not", () => {
  assert.equal(pickNeedsLoad({ model: "/m/a.gguf", variant: null }, loaded), true);
  assert.equal(pickNeedsLoad({ model: "", variant: null }, loaded), false);
});
