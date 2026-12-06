// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  estimateAdapterBytes,
  getEstimatedSize,
} from "../src/features/export/constants.ts";
import { readSrc } from "./helpers/kit.ts";

// Qwen3-0.6B rank 8 on all linear layers: 28 x 180,224 = 5,046,272 adapter parameters in a 20,236,458-byte
// fp32 file; the Q8_0 GGUF LoRA Studio wrote on a Mac was 7,969,056 bytes, the old fixed label said "~100 MB".
const PARAMS = 5_046_272;
const FILE_BYTES = 20_236_458;

test("a GGUF LoRA is sized from the adapter's parameter count and output type", () => {
  const q8 = estimateAdapterBytes({ params: PARAMS, rank: 8, ggufOuttype: "q8_0" });
  assert.ok(q8 != null && Math.abs(q8 - 7_969_056) / 7_969_056 < 0.1, String(q8));
  assert.equal(estimateAdapterBytes({ params: PARAMS, rank: 8, ggufOuttype: "f16" }), PARAMS * 2);
  assert.equal(estimateAdapterBytes({ params: PARAMS, rank: 8, ggufOuttype: "f32" }), PARAMS * 4);
  // Rank a multiple of 32: both LoRA matrices quantize to Q8_0.
  assert.equal(
    estimateAdapterBytes({ params: 3200, rank: 32, ggufOuttype: "q8_0" }),
    3400,
  );
  assert.equal(
    getEstimatedSize("lora", [], null, { params: PARAMS, rank: 8, ggufOuttype: "q8_0" }),
    "~7.7 MB",
  );
});

test("a safetensors adapter export is sized from the adapter file", () => {
  assert.equal(
    getEstimatedSize("lora", [], null, { params: PARAMS, bytes: FILE_BYTES, rank: 8 }),
    "~20 MB",
  );
});

test("an unknown adapter keeps the old rank-bounded guess", () => {
  assert.equal(getEstimatedSize("lora", [], null), "~100 MB");
  assert.equal(getEstimatedSize("lora", [], null, { rank: 8, ggufOuttype: "q8_0" }), "~100 MB");
});

test("the Export page passes the run's adapter numbers and the chosen output type", () => {
  const page = readSrc("features/export/export-page.tsx");
  assert.match(page, /params: selectedModelData\?\.adapter_params/);
  assert.match(page, /bytes: selectedModelData\?\.adapter_bytes/);
  assert.match(page, /exportMethod === "gguf" \|\| loraAsGguf\s*\?\s*loraGgufOuttype/);
});
