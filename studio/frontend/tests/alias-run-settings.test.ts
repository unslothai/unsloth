// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { aliasLoadSettingsFromRunSettings, aliasRunSettingsModelId } = await import(
  "../src/features/settings/api/alias-run-settings.ts"
);

test("an alias reads the saved run settings of its repo, across quants", () => {
  assert.equal(aliasRunSettingsModelId("unsloth/Qwen3-4B-GGUF:Q4_K_M"), "unsloth/Qwen3-4B-GGUF");
  assert.equal(aliasRunSettingsModelId(" unsloth/Qwen3-4B-GGUF "), "unsloth/Qwen3-4B-GGUF");
  assert.equal(aliasRunSettingsModelId("unsloth/Qwen3-0.6B-GGUF:UD-Q8_K_XL"), "unsloth/Qwen3-0.6B-GGUF");
  // Only a real quant suffix is dropped: tags and path colons are part of the identity.
  assert.equal(aliasRunSettingsModelId("qwen:latest"), "qwen:latest");
  assert.equal(
    aliasRunSettingsModelId("ollama-manifest:library/model:latest"),
    "ollama-manifest:library/model:latest",
  );
  assert.equal(aliasRunSettingsModelId("/models/run:1/model.gguf"), "/models/run:1/model.gguf");
});

test("filling from a saved setting copies its context, KV cache and speculative decoding", () => {
  assert.deepEqual(
    aliasLoadSettingsFromRunSettings({
      customContextLength: null,
      maxSeqLength: 32768,
      kvCacheDtype: "q8_0",
      speculativeType: null,
    }),
    { max_seq_length: 32768, kv_cache_dtype: "q8_0", speculative_type: undefined },
  );
  // An MLX-only mode is not an alias choice and would fail the save, so it falls back to Auto.
  assert.deepEqual(
    aliasLoadSettingsFromRunSettings({
      customContextLength: 16384,
      maxSeqLength: null,
      kvCacheDtype: null,
      speculativeType: "eagle3",
    }),
    { max_seq_length: 16384, kv_cache_dtype: undefined, speculative_type: undefined },
  );
  assert.equal(
    aliasLoadSettingsFromRunSettings({
      customContextLength: null,
      maxSeqLength: null,
      kvCacheDtype: null,
      speculativeType: "ngram",
    }).speculative_type,
    "ngram",
  );
  // A blank saved field clears the alias field back to Auto.
  assert.deepEqual(
    aliasLoadSettingsFromRunSettings({
      customContextLength: null,
      maxSeqLength: null,
      kvCacheDtype: null,
      speculativeType: null,
    }),
    { max_seq_length: undefined, kv_cache_dtype: undefined, speculative_type: undefined },
  );
});
