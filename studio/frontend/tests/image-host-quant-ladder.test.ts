// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { largestCardMemoryGb } from "../src/hooks/gpu-vram.ts";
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

// CPU-only host: the image picker judges 0.7 x free RAM.
const cpuHost = (freeRamGb: number) => ({
  fitOf: (bytes: number) => classifyMediaGgufFit(bytes, 0, freeRamGb),
  anyBudget: true,
  budgetKnown: true,
  cardGb: 0,
  hostQuantLadder: true,
});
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
  assert.deepEqual(recommended(klein, KLEIN.toLowerCase(), cpuHost(26)), ["Q8_0"]);
});

test("a roomy Mac gets the same ladder", () => {
  assert.deepEqual(recommended(klein, KLEIN, macHost(18)), ["Q8_0"]);
  assert.deepEqual(recommended(zimage, ZIMAGE, macHost(32)), ["Q6_K"]);
});

test("a rung needs room for three times its weights, else the repo default stays", () => {
  // A rung needs 3 x its weights to fit in 0.7 x free RAM.
  assert.deepEqual(recommended(zimage, ZIMAGE, cpuHost(22)), ["Q6_K"]);
  assert.deepEqual(recommended(zimage, ZIMAGE, cpuHost(21)), ["Q4_K_M"]);
  assert.deepEqual(recommended(klein, KLEIN, cpuHost(18)), ["Q8_0"]);
  assert.deepEqual(recommended(klein, KLEIN, cpuHost(17)), ["Q4_K_M"]);
});

test("a host too small for the default still steps down as before", () => {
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
  const withFootprint = (rows: typeof zimage, footprints: Record<string, number>) =>
    rows.map((row) => ({ ...row, download_size_bytes: (footprints[row.quant] ?? 0) * 1e9 }));
  const z = withFootprint(zimage, { Q6_K: 13.8, Q8_0: 15.6, Q4_K_M: 12.2 });
  const k = withFootprint(klein, { Q8_0: 12.7, Q6_K: 11.8, Q4_K_M: 11.0 });
  assert.deepEqual(recommended(z, ZIMAGE, cpuHost(19)), ["Q6_K"]);
  assert.deepEqual(recommended(z, ZIMAGE, cpuHost(18)), ["Q4_K_M"]);
  assert.deepEqual(recommended(k, KLEIN, cpuHost(17)), ["Q8_0"]);
  assert.deepEqual(recommended(k, KLEIN, cpuHost(16)), ["Q4_K_M"]);
  assert.deepEqual(recommended(z, ZIMAGE, macHost(32)), ["Q6_K"]);
  assert.deepEqual(recommended(k, KLEIN, macHost(32)), ["Q8_0"]);
});

const FLUX3 = "unsloth/flux-3-image-klein-GGUF";
const flux3 = [
  quant("BF16", 10.34),
  quant("Q8_0", 5.67),
  quant("Q6_K", 4.47),
  quant("Q5_K_M", 3.93),
  quant("Q4_K_M", 3.42),
];
// PyTorch has no GPU, but sd.cpp draws the picture on the card through Vulkan.
const vulkanHost = (freeRamGb: number, cardGb: number) => ({ ...cpuHost(freeRamGb), vulkanCardGb: cardGb });

test("a card that draws through Vulkan gets the accurate file when it has the room", () => {
  for (const [rows, repo, pick] of [
    [flux3, FLUX3, "Q6_K"],
    [zimage, ZIMAGE, "Q6_K"],
    [q21, Q21, "Q6_K"],
    [klein, KLEIN, "Q8_0"],
  ] as const) {
    assert.deepEqual(recommended(rows, repo, vulkanHost(40, 16)), [pick], repo);
    assert.deepEqual(recommended(rows, repo, vulkanHost(40, 16)), recommended(rows, repo, cpuHost(40)), repo);
  }
});

test("on a Vulkan card the room is the card's, not the system memory's", () => {
  // 0.7 x 8 GB = 5.6 GB holds Z-Image's 5.02 but not Qwen-Image-2.1's 5.84.
  assert.deepEqual(recommended(zimage, ZIMAGE, vulkanHost(64, 8)), ["Q6_K"]);
  assert.deepEqual(recommended(q21, Q21, vulkanHost(64, 8)), ["Q4_K_M"]);
  for (const [rows, repo] of [[flux3, FLUX3], [zimage, ZIMAGE], [q21, Q21], [klein, KLEIN]] as const) {
    assert.deepEqual(recommended(rows, repo, vulkanHost(64, 4)), ["Q4_K_M"], repo);
  }
  // A card nobody could read, and a PC short of system memory.
  assert.deepEqual(recommended(klein, KLEIN, vulkanHost(64, 0)), ["Q4_K_M"]);
  assert.deepEqual(recommended(flux3, FLUX3, vulkanHost(16, 16)), ["Q4_K_M"]);
});

test("the list takes the drawing device from the server and the card from the Vulkan inventory", () => {
  const src = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
  assert.match(src("hooks/use-gpu-info.ts"), /imageGgufVulkan: data\?\.image_gguf_vulkan === true/);
  const pickers = src("features/model-picker/components/model-selector/pickers.tsx");
  assert.match(pickers, /hostQuantLadder && !hostIsMac && imageGgufVulkan\s*\?\s*\(vulkanGpu\.largestCardMemoryGb \?\? 0\)/);
  assert.match(pickers, /hostQuantLadder,\s*vulkanCardGb,\s*repoId,\s*tablesStream/);
});

test("the room is one real card's, however many GPUs the PC lists", () => {
  const card = (memory_total_gb?: number) => ({ memory_total_gb });
  const igpu = { memory_total_gb: 32, shared_memory: true };
  assert.equal(largestCardMemoryGb([card(4)]), 4);
  assert.equal(largestCardMemoryGb([card(4), card(8), igpu]), 8);
  assert.equal(largestCardMemoryGb([igpu]), 32);
  assert.equal(largestCardMemoryGb([card(), igpu]), 0);
  assert.equal(largestCardMemoryGb([]), 0);
});
