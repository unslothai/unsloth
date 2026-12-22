// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { recommendedQuantForDevice } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { classifyGgufFit } from "../src/lib/gguf-fit.ts";

const variant = (quant: string, size: number, download: number) => ({
  quant,
  size_bytes: size,
  download_size_bytes: download,
});

// /api/inference/gguf-variants for unsloth/Qwen3.5-9B-GGUF and unsloth/Qwen3.6-35B-A3B-MTP-GGUF.
const QWEN35_9B = [
  variant("Q8_0", 9527502048, 10445668128),
  variant("UD-Q4_K_XL", 5966095584, 6884261664),
  variant("Q4_K_M", 5680522464, 6598688544),
  variant("Q3_K_M", 4673643744, 5591809824),
  variant("UD-IQ2_M", 3649365216, 4567531296),
  variant("UD-IQ2_XXS", 3190613216, 4108779296),
];
const QWEN36_35B_A3B = [
  variant("UD-Q8_K_XL", 39099447584, 39998731168),
  variant("UD-Q4_K_XL", 22853663008, 23752946592),
  variant("UD-IQ4_NL", 18536192288, 19435475872),
  variant("UD-IQ3_S", 15346432288, 16245715872),
  variant("UD-IQ3_XXS", 14069266720, 14968550304),
  variant("UD-Q2_K_XL", 12574128416, 13473412000),
  variant("UD-IQ1_M", 11366414624, 12265698208),
];

const pick = (variants: typeof QWEN35_9B, gpuGb: number, systemRamGb: number) =>
  recommendedQuantForDevice(
    variants,
    (sizeBytes) => classifyGgufFit(sizeBytes, { gpuGb, systemRamGb }),
    variants.find((v) => v.quant === "UD-Q4_K_XL") ?? null,
    gpuGb,
  )?.quant;

test("a 16 GB CPU-only machine keeps the Q4 default of a 9B model", () => {
  assert.equal(
    classifyGgufFit(6884261664, { gpuGb: 0, systemRamGb: 10 }),
    "ram",
  );
  assert.equal(pick(QWEN35_9B, 0, 10), "UD-Q4_K_XL");
  assert.equal(pick(QWEN35_9B, 0, 12), "UD-Q4_K_XL");
});

test("an 8-12 GB card with 32 GB of RAM keeps the Q4 default of a MoE model", () => {
  assert.equal(pick(QWEN36_35B_A3B, 8, 24), "UD-Q4_K_XL");
  assert.equal(pick(QWEN36_35B_A3B, 12, 24), "UD-Q4_K_XL");
});

test("a quant larger than VRAM plus free RAM is still not recommended", () => {
  assert.equal(
    classifyGgufFit(23752946592, { gpuGb: 8, systemRamGb: 10 }),
    "oom",
  );
  assert.equal(pick(QWEN36_35B_A3B, 8, 10), "UD-IQ3_XXS");
  assert.equal(
    classifyGgufFit(10445668128, { gpuGb: 0, systemRamGb: 10 }),
    "oom",
  );
  assert.equal(pick(QWEN35_9B, 0, 6), "UD-IQ2_M");
});

test("a unified device cannot spill its weights back into the same RAM", async () => {
  const { fitsDevice, hfModelFitsDevice } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  const sizeBytes = 18 * 1024 ** 3;
  const budget = { gpuGb: 16, systemRamGb: 16 };
  assert.equal(classifyGgufFit(sizeBytes, budget), "partial");
  assert.equal(classifyGgufFit(sizeBytes, { ...budget, unifiedLoadBudgetGb: 12 }), "oom");
  assert.equal(fitsDevice({ sizeBytes, ...budget, hostPooledMemory: true }), false);
  assert.equal(fitsDevice({ sizeBytes, gpuGb: 0, systemRamGb: 24, hostPooledMemory: true }), true);
  assert.equal(hfModelFitsDevice(
    { id: "unsloth/Qwen3.6-27B-UD-MLX-4bit", curatedSizeBytes: sizeBytes },
    { memoryTotalGb: 16, systemRamAvailableGb: 16, budgetKnown: true },
  ), false);
});

test("the Hub and picker count only RAM outside a shared GGUF pool", async () => {
  const { hfModelFitsDevice } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  const { systemRamAvailableOutsideSharedPoolGb } = await import("../src/hooks/gpu-vram.ts");
  const row = { id: "org/model-GGUF", estimatedSizeBytes: 7 * 1024 ** 3, isGguf: true };
  for (const available of [8, 12]) {
    const systemRamAvailableGb = systemRamAvailableOutsideSharedPoolGb(available, 8);
    const gpu = { memoryTotalGb: 8, systemRamAvailableGb, budgetKnown: true };
    const fit = classifyGgufFit(row.estimatedSizeBytes, { gpuGb: 8, systemRamGb: systemRamAvailableGb });
    assert.equal(fit, available === 8 ? "oom" : "partial");
    assert.equal(hfModelFitsDevice(row, gpu, { hostPooledMemory: true }), fit !== "oom");
    assert.equal(hfModelFitsDevice(row, gpu, { hostPooledMemory: true, mediaLoad: true }), false);
  }
});
