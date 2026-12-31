// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  sttModelVariant,
  tinyasrPackLanguages,
} from "../src/features/settings/stores/stt-model-catalog.ts";

// TinyASR packs require an explicit language and expose one quant per pack.
test("TinyASR pack exposes its languages and carries a pinned quant", () => {
  const model = "amx-community/TinyASR-GGUF";
  assert.deepEqual(
    tinyasrPackLanguages(`${model}:tinyasr-hi-mr-ur-q4_0`),
    ["hi", "mr", "ur"],
  );
  assert.equal(tinyasrPackLanguages("qwen3-asr-0.6b"), null);
  assert.equal(sttModelVariant(model, "tinyasr-hi-mr-ur-q4_0"), "tinyasr-hi-mr-ur-q4_0");
});
