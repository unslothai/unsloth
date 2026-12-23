// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { makeSeedConfig, swapSeedSourceType } = await import(
  "../src/features/recipe-studio/utils/config-factories.ts"
);
const { buildSeedConfig } = await import(
  "../src/features/recipe-studio/utils/payload/builders-seed.ts"
);
const { buildModelConfig } = await import(
  "../src/features/recipe-studio/utils/payload/builders-model.ts"
);
const { buildLlmToolConfig } = await import(
  "../src/features/recipe-studio/utils/payload/builders-llm.ts"
);
const { buildValidatorColumn } = await import(
  "../src/features/recipe-studio/utils/payload/builders-validator.ts"
);
const { importRecipePayload } = await import(
  "../src/features/recipe-studio/utils/import/importer.ts"
);
const { buildRecipePayload } = await import(
  "../src/features/recipe-studio/utils/payload/build-payload.ts"
);

const RECIPES = new URL(
  "../src/features/data-recipes/learning-recipes/",
  import.meta.url,
);

test("a new documents seed samples chunks from the whole upload", () => {
  const seed = {
    ...makeSeedConfig("s1", [], "unstructured"),
    // biome-ignore lint/style/useNamingConvention: api schema
    hf_path: "/tmp/seed.parquet",
  };
  assert.equal(buildSeedConfig(seed, [])?.sampling_strategy, "shuffle");
  assert.equal(makeSeedConfig("s2", [], "hf").sampling_strategy, "ordered");
});

test("the PDF QA template samples chunks from the whole upload", () => {
  const { snapshot } = importRecipePayload(
    readFileSync(new URL("pdf-grounded-qa.json", RECIPES), "utf8"),
  );
  assert.ok(snapshot);
  const built = buildRecipePayload(
    snapshot.configs,
    snapshot.nodes,
    snapshot.edges,
    snapshot.processors,
    snapshot.layoutDirection,
    snapshot.auxNodePositions,
  );
  assert.equal(built.payload.recipe.seed_config?.sampling_strategy, "shuffle");
});

test("swapping a seed to Documents samples chunks from the whole upload", () => {
  const hf = makeSeedConfig("s1", [], "hf");
  const docs = swapSeedSourceType(hf, "unstructured");
  assert.equal(docs.sampling_strategy, "shuffle");
  assert.equal(swapSeedSourceType(docs, "local").sampling_strategy, "ordered");
  const pinned = { ...docs, sampling_strategy: "ordered" as const };
  assert.equal(
    swapSeedSourceType(pinned, "unstructured").sampling_strategy,
    "ordered",
  );
});

test("typed decimal commas and grouping dots reach the recipe", () => {
  const seed = {
    ...makeSeedConfig("s", [], "unstructured"),
    resolved_paths: ["/tmp/a.txt"],
    unstructured_chunk_size: "1.500",
    unstructured_chunk_overlap: "1.000",
  };
  const source = buildSeedConfig(seed as never, [])?.source as Record<string, unknown>;
  assert.deepEqual([source.chunk_size, source.chunk_overlap], [1500, 1000]);

  const model = buildModelConfig(
    {
      name: "m",
      model: "x",
      inference_temperature: "0,7",
      inference_top_p: "0.95",
      inference_max_tokens: "16.384",
      inference_timeout: "1.200",
    } as never,
    [],
  );
  assert.deepEqual(model.inference_parameters, {
    temperature: 0.7,
    top_p: 0.95,
    max_tokens: 16384,
    timeout: 1200,
  });
});

test("a tool timeout keeps its fraction and a validator batch keeps its thousands", () => {
  const timeout = (typed: string) =>
    buildLlmToolConfig({ tool_alias: "t", providers: ["p"], timeout_sec: typed } as never, [])?.timeout_sec;
  assert.deepEqual(["1.500", "0,5", "30", "1,000"].map(timeout), [1.5, 0.5, 30, 1000]);

  const batch = (typed: string) =>
    buildValidatorColumn(
      { name: "v", validator_type: "json", target_columns: ["a"], batch_size: typed } as never,
      [],
    ).batch_size;
  assert.deepEqual(["1,000", "1.000", "1 000", "25", ""].map(batch), [1000, 1000, 1000, 25, 10]);
});
