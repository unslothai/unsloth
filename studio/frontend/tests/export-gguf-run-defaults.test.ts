// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  defaultGgufTarget,
  exportBaseModelLabel,
} from "../src/features/export/lib/gguf-run.ts";

const SNAPSHOT =
  "/home/u/.cache/huggingface/hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0";

test("a GGUF run names its repo and quant, not the cache path", () => {
  assert.equal(
    exportBaseModelLabel(SNAPSHOT, {
      repo: "unsloth/Qwen3.5-0.8B-GGUF",
      filename: "Qwen3.5-0.8B-Q4_K_M.gguf",
      quant: "Q4_K_M",
    }),
    "unsloth/Qwen3.5-0.8B-GGUF (Q4_K_M)",
  );
  assert.equal(
    exportBaseModelLabel(null, {
      repo: null,
      filename: "my-Q8_0.gguf",
      quant: "Q8_0",
    }),
    "my-Q8_0.gguf",
  );
});

test("an HF cache snapshot base shows its repo id; other bases are unchanged", () => {
  assert.equal(
    exportBaseModelLabel(SNAPSHOT, null),
    "unsloth/Qwen3.5-0.8B-GGUF",
  );
  assert.equal(
    exportBaseModelLabel(
      "C:\\hf\\hub\\models--org--name\\snapshots\\abc",
      null,
    ),
    "org/name",
  );
  assert.equal(
    exportBaseModelLabel("unsloth/Llama-3.2-1B", null),
    "unsloth/Llama-3.2-1B",
  );
  assert.equal(exportBaseModelLabel("/data/my-model", null), "/data/my-model");
  assert.equal(exportBaseModelLabel(null, null), "—");
});

test("a GGUF run defaults to the LoRA adapter target; other runs keep theirs", () => {
  assert.equal(defaultGgufTarget("model", true, false), "lora");
  assert.equal(defaultGgufTarget("lora", false, true), "model");
  assert.equal(defaultGgufTarget("model", false, false), "model");
  assert.equal(defaultGgufTarget("lora", false, false), "lora");
});
