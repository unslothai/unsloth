// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { classifyMediaGgufFit } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { hfModelFitsDevice } from "../src/features/model-picker/components/model-selector/recommended-fit.ts";
import { pickerOrderedGgufVariants } from "../src/features/model-picker/components/model-selector/variant-order.ts";

const GIB = 1024 ** 3;
const KLEIN = "unsloth/FLUX.2-klein-4B-GGUF";
const file = (quant: string, gib: number) => ({
  filename: `m-${quant}.gguf`,
  quant,
  size_bytes: gib * GIB,
  download_size_bytes: gib * GIB,
});
const klein = [file("BF16", 7.22), file("Q8_0", 4.03), file("Q6_K", 3.14), file("Q4_K_M", 2.42), file("Q3_K_M", 1.93)];

const onMac = (gb: number, largestGb?: number) => {
  const plain = (bytes: number) => classifyMediaGgufFit(bytes, gb, 0);
  const fitOf = (bytes: number) => classifyMediaGgufFit(bytes, gb, 0, largestGb);
  const budget = { fitOf, ladderFitOf: plain, largestGb, anyBudget: true, budgetKnown: true, cardGb: 0 };
  const { recommended } = pickerOrderedGgufVariants(klein, "Q4_K_M", { ...budget, hostQuantLadder: true, repoId: KLEIN });
  return { star: [...recommended], fits: klein.filter((v) => fitOf(v.size_bytes) !== "oom").map((v) => v.quant) };
};

test("an 8 GB Mac gets the star on the file that loads", () => {
  assert.deepEqual(onMac(8), { star: ["Q4_K_M"], fits: ["Q8_0", "Q6_K", "Q4_K_M", "Q3_K_M"] });
  assert.deepEqual(onMac(8, 2), { star: ["Q3_K_M"], fits: ["Q3_K_M"] });
  assert.deepEqual(onMac(8, 1), { star: [], fits: [] });
});

test("the server's limit does not take the larger file from a Mac that has room for it", () => {
  assert.deepEqual(onMac(18, 9.5).star, ["Q8_0"]);
  assert.deepEqual(onMac(18, 4).star, ["Q4_K_M"]);
});

test("the list of models that fit leaves out a model of which no file loads", () => {
  const gpu = { memoryTotalGb: 8, systemRamAvailableGb: 0, budgetKnown: true, backend: "mps" };
  const listed = (id: string, limits: Record<string, number>) =>
    hfModelFitsDevice({ id, isGguf: true }, gpu, { mediaLoad: true, hostPooledMemory: true, mediaGgufMaxGb: limits });
  const limits = { [KLEIN.toLowerCase()]: 2, "unsloth/flux.2-klein-9b-gguf": 0 };
  assert.equal(listed(KLEIN, limits), true);
  assert.equal(listed("unsloth/FLUX.2-klein-9B-GGUF", limits), false);
  assert.equal(listed("unsloth/FLUX.2-klein-9B-GGUF", {}), true);
});
