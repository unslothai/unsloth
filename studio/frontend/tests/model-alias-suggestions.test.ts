// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { aliasModelSuggestions } from "../src/features/settings/api/openai-model-catalog.ts";

test("alias suggestions list the loaded model first, GGUFs pinned to their quant", () => {
  const models = [
    { id: "unsloth/gemma-3-1b-it", loaded: false },
    { id: "unsloth/Qwen3-4B-GGUF", loaded: true, quant: "Q4_K_M" },
    // The catalog's own pinned row duplicates the loaded one.
    { id: "unsloth/Qwen3-4B-GGUF:Q4_K_M", loaded: true, quant: "Q4_K_M" },
    { id: "qwen2", loaded: true },
  ];
  assert.deepEqual(aliasModelSuggestions(models, new Set(["qwen2"])), [
    { id: "unsloth/Qwen3-4B-GGUF:Q4_K_M", loaded: true },
    { id: "unsloth/gemma-3-1b-it", loaded: false },
  ]);
});
