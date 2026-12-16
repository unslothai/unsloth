// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { classifyMediaGgufFit } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { pickerOrderedGgufVariants } from "../src/features/model-picker/components/model-selector/variant-order.ts";

const GB = 1024 ** 3;
const quant = (name: string, gb: number, downloaded = false) => ({
  quant: name,
  filename: `m-${name}.gguf`,
  size_bytes: gb * GB,
  downloaded,
});
// File sizes in GiB.
const KLEIN = "unsloth/FLUX.2-klein-4B-GGUF";
const klein = [
  quant("BF16", 7.22),
  quant("Q8_0", 4.0),
  quant("Q6_K", 3.18),
  quant("Q5_K_M", 2.86),
  quant("Q4_K_M", 2.42),
  quant("Q3_K_M", 1.97),
];
const ZIMAGE = "unsloth/Z-Image-Turbo-GGUF";
const zimage = [
  quant("BF16", 11.46),
  quant("Q8_0", 6.72),
  quant("Q6_K", 5.02),
  quant("Q5_K_M", 4.3),
  quant("Q4_K_M", 3.59),
];
const Q21 = "unsloth/Qwen-Image-2.1-GGUF";
const q21 = [
  quant("F16", 13.25),
  quant("Q8_0", 7.12),
  quant("Q6_K", 5.84),
  quant("Q5_K_M", 5.02),
  quant("Q4_K_M", 3.91),
];

// CPU-only host: no torch GPU, so the image picker judges 0.7 x free RAM.
const cpuHost = (freeRamGb: number) => ({
  fitOf: (bytes: number) => classifyMediaGgufFit(bytes, 0, freeRamGb),
  anyBudget: true,
  budgetKnown: true,
  cardGb: 0,
  hostQuantLadder: true,
});
// Apple Silicon (MLX device): one pooled device of total unified memory, no separate RAM term.
const macHost = (unifiedGb: number) => ({
  fitOf: (bytes: number) => classifyMediaGgufFit(bytes, unifiedGb, 0),
  anyBudget: true,
  budgetKnown: true,
  cardGb: 0,
  hostQuantLadder: true,
});
type Budget = ReturnType<typeof cpuHost>;
const recommended = (variants: typeof klein, repoId: string, budget: Budget) => [
  ...pickerOrderedGgufVariants(variants, "Q4_K_M", { ...budget, repoId }).recommended,
];

test("a roomy CPU-only host gets Q6_K for image GGUFs, and Q8_0 for FLUX.2 klein 4B", () => {
  assert.deepEqual(recommended(zimage, ZIMAGE, cpuHost(26)), ["Q6_K"]);
  assert.deepEqual(recommended(q21, Q21, cpuHost(26)), ["Q6_K"]);
  // klein's Q6_K misses the accuracy bar, so its ladder is Q8_0 alone.
  assert.deepEqual(recommended(klein, KLEIN, cpuHost(26)), ["Q8_0"]);
  // The repo id is matched case-insensitively.
  assert.deepEqual(recommended(klein, KLEIN.toLowerCase(), cpuHost(26)), ["Q8_0"]);
});

test("a roomy Mac gets the same ladder", () => {
  assert.deepEqual(recommended(klein, KLEIN, macHost(18)), ["Q8_0"]);
  assert.deepEqual(recommended(zimage, ZIMAGE, macHost(32)), ["Q6_K"]);
});

test("a rung needs room for three times its weights, else the repo default stays", () => {
  // Z-Image Q6_K: 3 x 5.02 = 15.06 GiB against 0.7 x 22 = 15.4 fits, 0.7 x 21 = 14.7 does not.
  assert.deepEqual(recommended(zimage, ZIMAGE, cpuHost(22)), ["Q6_K"]);
  assert.deepEqual(recommended(zimage, ZIMAGE, cpuHost(21)), ["Q4_K_M"]);
  // klein Q8_0: 3 x 4.0 = 12 against 0.7 x 18 = 12.6 fits, 0.7 x 17 = 11.9 does not (no fallback to its Q6_K).
  assert.deepEqual(recommended(klein, KLEIN, cpuHost(18)), ["Q8_0"]);
  assert.deepEqual(recommended(klein, KLEIN, cpuHost(17)), ["Q4_K_M"]);
});

test("a host too small for the default still steps down as before", () => {
  // Q4_K_M (2.42) does not fit 0.7 x 3 = 2.1: the largest comfortable quant below it.
  assert.deepEqual(recommended(klein, KLEIN, cpuHost(3)), ["Q3_K_M"]);
});

test("the ladder is off for GPU hosts and when the caller does not ask for it", () => {
  const cuda = {
    fitOf: (bytes: number) => classifyMediaGgufFit(bytes, 24, 64),
    anyBudget: true,
    budgetKnown: true,
    cardGb: 0,
  };
  assert.deepEqual([...pickerOrderedGgufVariants(zimage, "Q4_K_M", cuda).recommended], ["Q4_K_M"]);
  assert.deepEqual(
    [...pickerOrderedGgufVariants(klein, "Q4_K_M", { ...cuda, repoId: KLEIN }).recommended],
    ["Q4_K_M"],
  );
  assert.deepEqual(
    recommended(zimage, ZIMAGE, { ...cpuHost(26), hostQuantLadder: false }),
    ["Q4_K_M"],
  );
});

test("a repo without a ladder rung keeps today's pick", () => {
  const only = [quant("Q4_0", 2.3), quant("Q4_K_M", 2.42), quant("BF16", 7.22)];
  assert.deepEqual(recommended(only, "someone/x-GGUF", cpuHost(26)), ["Q4_K_M"]);
});

test("a listed download footprint (encoder + VAE included) is the room a rung needs, not three times the weights", () => {
  // As the picker lists them: Z-Image-Turbo Q6_K 13.8 GB and klein Q8_0 12.7 GB with their companions.
  const withFootprint = (rows: typeof zimage, footprints: Record<string, number>) =>
    rows.map((row) => ({ ...row, download_size_bytes: (footprints[row.quant] ?? 0) * 1e9 }));
  const z = withFootprint(zimage, { Q6_K: 13.8, Q8_0: 15.6, Q4_K_M: 12.2 });
  const k = withFootprint(klein, { Q8_0: 12.7, Q6_K: 11.8, Q4_K_M: 11.0 });
  // 13.8 GB = 12.85 GiB fits 0.7 x 19 = 13.3 GiB; three times the weights would need 22 GiB free.
  assert.deepEqual(recommended(z, ZIMAGE, cpuHost(19)), ["Q6_K"]);
  assert.deepEqual(recommended(z, ZIMAGE, cpuHost(18)), ["Q4_K_M"]);
  // 12.7 GB = 11.83 GiB fits 0.7 x 17 = 11.9.
  assert.deepEqual(recommended(k, KLEIN, cpuHost(17)), ["Q8_0"]);
  assert.deepEqual(recommended(k, KLEIN, cpuHost(16)), ["Q4_K_M"]);
  // A 32 GB Mac (unified, 0.7 x 32 = 22.4 GiB) takes both.
  assert.deepEqual(recommended(z, ZIMAGE, macHost(32)), ["Q6_K"]);
  assert.deepEqual(recommended(k, KLEIN, macHost(32)), ["Q8_0"]);
});
