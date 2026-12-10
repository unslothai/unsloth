// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  attachedLoraAdapters,
  loraBaseKey,
  loraScaleSupported,
  splitLoraChoicesByBase,
  withLoraScale,
  withoutLoraAdapter,
} from "../src/features/model-picker/model-config/lora-adapter-args.ts";
import {
  loraCollection,
  normalizeShelf,
} from "../src/features/model-picker/model-config/lora-shelf.ts";

const A = "/exports/qwen-pirate-lora-f16.gguf";
const B = "/exports/qwen-json-lora-f16.gguf";
const WIN = "C:\\exports\\qwen-lora.gguf";

test("scale 1 writes --lora, any other scale writes one --lora-scaled FNAME:SCALE entry", () => {
  assert.deepEqual(withLoraScale(["--top-k", "20", "--lora", A], A, 0.5), [
    "--top-k",
    "20",
    "--lora-scaled",
    `${A}:0.5`,
  ]);
  assert.deepEqual(withLoraScale(["--lora-scaled", `${A}:0.5`], A, 1), ["--lora", A]);
  // Re-scaling one adapter leaves the other stacked adapter alone.
  const stacked = withLoraScale(["--lora", A, "--lora", B], B, 0.25);
  assert.deepEqual(
    attachedLoraAdapters(stacked).map((a) => [a.path, a.scale]),
    [
      [A, null],
      [B, 0.25],
    ],
  );
});

test("a path llama.cpp would split on ':' stays at --lora", () => {
  assert.equal(loraScaleSupported(A), true);
  assert.equal(loraScaleSupported(WIN), false);
  assert.deepEqual(withLoraScale(null, WIN, 0.5), ["--lora", WIN]);
});

test("adapters are grouped by the base model they were trained from", () => {
  assert.equal(loraBaseKey("unsloth/Qwen3-0.6B-GGUF"), "qwen3-0.6b");
  assert.equal(loraBaseKey("unsloth/Qwen3-0.6B-unsloth-bnb-4bit"), "qwen3-0.6b");
  assert.equal(loraBaseKey("Qwen/Qwen3-0.6B"), "qwen3-0.6b");
  assert.equal(loraBaseKey(null), null);
  const { matching, other } = splitLoraChoicesByBase(
    [
      { path: A, label: "a", baseModel: "unsloth/Qwen3-0.6B" },
      { path: B, label: "b", baseModel: "unsloth/Llama-3.2-1B-Instruct" },
      { path: "/c.gguf", label: "c", baseModel: null },
    ],
    "unsloth/Qwen3-0.6B-GGUF",
  );
  assert.deepEqual(matching.map((c) => c.path), [A]);
  assert.deepEqual(other.map((c) => c.path), [B, "/c.gguf"]);
});

test("the collection keeps switched-off adapters and adopts attached ones it hasn't seen", () => {
  const attached = attachedLoraAdapters(["--lora-scaled", `${B}:0.25`, "--lora", "/typed.gguf"]);
  assert.deepEqual(
    loraCollection(
      [
        { path: A, scale: 0.75 },
        { path: B, scale: 1 },
      ],
      attached,
    ),
    [
      { path: A, scale: 0.75, enabled: false },
      { path: B, scale: 0.25, enabled: true },
      { path: "/typed.gguf", scale: 1, enabled: true },
    ],
  );
});

test("switching an adapter off removes only its flag", () => {
  assert.deepEqual(withoutLoraAdapter(["--lora", A, "--lora-scaled", `${B}:0.5`], A), [
    "--lora-scaled",
    `${B}:0.5`,
  ]);
});

test("a stored shelf is cleaned of junk and duplicates", () => {
  assert.deepEqual(
    normalizeShelf([{ path: A, scale: 0.5 }, { path: A }, { path: "" }, { scale: 2 }, { path: B, scale: "x" }]),
    [
      { path: A, scale: 0.5 },
      { path: B, scale: 1 },
    ],
  );
  assert.deepEqual(normalizeShelf("nope"), []);
});
