// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { buildSamplerColumn } = await import(
  "../src/features/recipe-studio/utils/payload/builders-sampler.ts"
);
const { getConfigErrors } = await import(
  "../src/features/recipe-studio/utils/validation.ts"
);

type SamplerConfig = Parameters<typeof buildSamplerColumn>[0];

function categoryConfig(weights?: Array<number | null>): SamplerConfig {
  return {
    id: "category-1",
    kind: "sampler",
    sampler_type: "category",
    name: "color",
    values: ["red", "green", "blue"],
    weights,
  };
}

test("matching category weights build at the values length", () => {
  const errors: string[] = [];
  const column = buildSamplerColumn(categoryConfig([2, 1, 4]), errors);

  assert.deepEqual(errors, []);
  assert.deepEqual(column.params, {
    values: ["red", "green", "blue"],
    weights: [2, 1, 4],
  });
  assert.deepEqual(getConfigErrors(categoryConfig([2, 1, 4])), []);
});

test("short category weights are validation and payload errors", () => {
  const config = categoryConfig([2]);
  const errors: string[] = [];
  const column = buildSamplerColumn(config, errors);

  assert.deepEqual(errors, ["Sampler color: weights missing values."]);
  const params = column.params as Record<string, unknown>;
  assert.equal(params.weights, undefined);
  assert.deepEqual(getConfigErrors(config), [
    "Weights must be set for all values.",
  ]);
});

test("sparse category weights are validation and payload errors", () => {
  const sparse = Array<number | null>(3);
  sparse[1] = 2;
  const config = categoryConfig(sparse);
  const errors: string[] = [];
  const column = buildSamplerColumn(config, errors);

  assert.deepEqual(errors, ["Sampler color: weights missing values."]);
  const params = column.params as Record<string, unknown>;
  assert.equal(params.weights, undefined);
  assert.deepEqual(getConfigErrors(config), [
    "Weights must be set for all values.",
  ]);
});

test("absent category weights stay unweighted", () => {
  const errors: string[] = [];
  const column = buildSamplerColumn(categoryConfig(), errors);

  assert.deepEqual(errors, []);
  assert.deepEqual(column.params, { values: ["red", "green", "blue"] });
  assert.deepEqual(getConfigErrors(categoryConfig()), []);
});

test("sparse conditional category weights are validation and payload errors", () => {
  const sparse = Array<number | null>(3);
  sparse[1] = 2;
  const config: SamplerConfig = {
    ...categoryConfig(),
    conditional_params: {
      warm: {
        sampler_type: "category",
        values: ["red", "green", "blue"],
        weights: sparse,
      },
    },
  };
  const errors: string[] = [];
  const column = buildSamplerColumn(config, errors);

  assert.deepEqual(errors, [
    "Sampler color: conditional 'warm' weights invalid.",
  ]);
  assert.equal(column.conditional_params, undefined);
  assert.deepEqual(getConfigErrors(config), [
    "Category conditional 'warm' weights must be set for all values.",
  ]);
});
