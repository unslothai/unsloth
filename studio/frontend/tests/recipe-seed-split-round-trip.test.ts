// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { importRecipePayload } = await import(
  "../src/features/recipe-studio/utils/import/importer.ts"
);
const { buildRecipePayload } = await import(
  "../src/features/recipe-studio/utils/payload/build-payload.ts"
);
const { parseSeedConfig } = await import(
  "../src/features/recipe-studio/utils/import/parsers/seed-config-parser.ts"
);

test("reopening a Data Recipe keeps the inspected dataset subset and split", () => {
  const path = "datasets/example/parallel/fr/validation*.parquet";
  const seed = parseSeedConfig({ source: { seed_type: "hf", path } }, "seed");
  assert.ok(seed);
  seed.hf_subset = "fr";
  seed.hf_split = "validation";
  const { payload, errors } = buildRecipePayload({ seed }, [], []);
  assert.deepEqual(errors, []);
  const reopened = importRecipePayload(JSON.stringify(payload));
  assert.deepEqual(reopened.errors, []);
  const loaded = Object.values(reopened.snapshot?.configs ?? {}).find(
    (config) => config.kind === "seed",
  );
  assert.ok(loaded);
  assert.equal(loaded.hf_path, path);
  assert.equal(loaded.hf_subset, "fr");
  assert.equal(loaded.hf_split, "validation");
});
