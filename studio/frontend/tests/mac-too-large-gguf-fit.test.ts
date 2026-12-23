// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// DeepSeek-V4.1-Flash on a 256 GB Mac: UD-Q8_K_XL does not fit and UD-IQ3_XXS is the largest that does.
// Sizes are the Hub's file sizes; the lookup table stays on disk.

import assert from "node:assert/strict";
import test from "node:test";
import { recommendedQuantForDevice } from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { fitVerdict } from "../src/features/model-picker/components/model-selector/fit-verdict.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import {
  classifyGgufFit,
  classifyGgufVariantFit,
} from "../src/lib/gguf-fit.ts";

registerBundlerResolver();
const { sortDownloadableGgufVariants } = await import(
  "../src/features/hub/lib/gguf-variant-sort.ts"
);

const GB = 1e9;
const variant = (quant: string, size: number, table: number) => ({
  quant,
  size_bytes: size * GB,
  download_size_bytes: (size + 1) * GB,
  lookup_table_bytes: table * GB,
});
const variants = [
  variant("UD-Q8_K_XL", 508.4, 202.8),
  variant("UD-Q4_K_XL", 506.9, 208.9),
  variant("UD-Q3_K_XL", 491.2, 208.9),
  variant("UD-IQ3_S", 423.6, 161.3),
  variant("UD-IQ3_XXS", 394.7, 161.3),
  variant("UD-Q2_K_XL", 334.8, 135.2),
  variant("UD-IQ2_XXS", 300.5, 135.2),
  variant("UD-IQ1_M", 250.4, 110.6),
  variant("UD-IQ1_S", 233.0, 110.6),
];
const mac = (ramGb: number, workingSetGb: number) => ({
  gpuGb: ramGb,
  systemRamGb: ramGb - 8,
  gpuCount: 1,
  unifiedLoadBudgetGb: Math.min(workingSetGb, ramGb - 8) * 0.85,
});
const pick = (host: ReturnType<typeof mac>) =>
  recommendedQuantForDevice(
    variants,
    (bytes) => classifyGgufFit(bytes, host),
    variants[1],
    0,
    true,
  )?.quant;

for (const workingSetGb of [245, 192]) {
  test(`a 256 GB Mac with a ${workingSetGb} GB wired limit is offered UD-IQ3_XXS`, () => {
    const host = mac(256, workingSetGb);
    const fits = variants.filter(
      (v) => classifyGgufVariantFit(v, host) !== "oom",
    );
    assert.deepEqual(
      fits.map((v) => v.quant),
      ["UD-IQ3_XXS", "UD-Q2_K_XL", "UD-IQ2_XXS", "UD-IQ1_M", "UD-IQ1_S"],
    );
    assert.equal(pick(host), "UD-IQ3_XXS");
  });
}

test("the Hub card preselects the largest version that fits with room to spare", () => {
  const sorted = sortDownloadableGgufVariants(
    variants as unknown as Parameters<typeof sortDownloadableGgufVariants>[0],
    mac(256, 245),
  );
  assert.equal(sorted[0]?.quant, "UD-IQ2_XXS");
  assert.equal(sorted.at(-1)?.quant, "UD-Q8_K_XL");
});

test("a shared pool says too large instead of promising offloading", () => {
  assert.equal(fitVerdict("oom", true)?.hintKey, "picker.unifiedTooLargeHint");
  assert.equal(
    fitVerdict("oom", false)?.hintKey,
    "composerModelPicker.fit.offloadsHint",
  );
  assert.equal(fitVerdict("fits", true), null);
});

test("a 512 GB Mac still runs UD-Q8_K_XL", () => {
  assert.notEqual(classifyGgufVariantFit(variants[0], mac(512, 384)), "oom");
});
