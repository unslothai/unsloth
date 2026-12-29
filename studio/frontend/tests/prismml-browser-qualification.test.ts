// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { ggufVariantDisplayLabel, sortDownloadableGgufVariants } = await import(
  "../src/features/hub/lib/gguf-variant-sort.ts"
);
const { recommendedQuantByGroup } = await import(
  "../src/features/model-picker/components/model-selector/variant-order.ts"
);

const packed = {
  filename: "Ternary-Bonsai-2-2B-PQ2_0.gguf",
  quant: "PQ2_0",
  size_bytes: 517_312_992,
  downloaded: true,
  runtime_requirement: {
    distribution_id: "prismml",
    release_tag: "prism-b12220-41c86f7",
    status: "requires_qualified_runtime" as const,
    qualified_runtime_ids: [],
  },
};
const stock = {
  filename: "Ternary-Bonsai-2-2B-Q2_0.gguf",
  quant: "Q2_0",
  size_bytes: 546_689_504,
  downloaded: false,
};
test("packed candidate remains selectable but is not the automatic browser choice", () => {
  const sorted = sortDownloadableGgufVariants([packed, stock], { gpuGb: 16 });
  assert.deepEqual(sorted.map((row) => row.quant), ["Q2_0", "PQ2_0"]);
  assert.match(ggufVariantDisplayLabel(packed), /PrismML runtime required/);
  assert.equal(ggufVariantDisplayLabel(stock), "Q2_0");
});
test("packed candidate is not recommended by memory fit alone", () => {
  const groups = [{ key: "text", title: null, description: null, variants: [packed, stock] }];
  const result = recommendedQuantByGroup(groups, "PQ2_0", {
    fitOf: () => "fits", anyBudget: true, budgetKnown: true, cardGb: 16,
  });
  assert.equal(result.get("text"), "Q2_0");
});


test("an installed required runtime is explicit and does not silently become the stock default", () => {
  const installed = {
    ...packed,
    runtime_requirement: {
      ...packed.runtime_requirement,
      status: "qualified_runtime_registered" as const,
      qualified_runtime_ids: ["verified-probe-profile"],
    },
  };
  assert.match(ggufVariantDisplayLabel(installed), /PrismML runtime installed/);
  assert.deepEqual(sortDownloadableGgufVariants([installed, stock], { gpuGb: 16 }).map((row) => row.quant), ["Q2_0", "PQ2_0"]);
});
