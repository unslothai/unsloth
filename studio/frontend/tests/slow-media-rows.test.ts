// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  IMAGE_CATALOG,
  catalogToModelOptions,
  curatedRowLabelFor,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";

const SCHEMES = ["int8", "fp8"];
// What the backend answers on an RTX 30 or newer card, shortened.
const RTX = {
  "unsloth/z-image-turbo-gguf": false,
  "unsloth/z-image-turbo-unsloth-bnb-4bit": true,
  "unsloth/flux-3-image-klein-gguf": false,
  "unsloth/flux.2-klein-4b-gguf": false,
};

const listed = (rows?: Record<string, boolean>) =>
  catalogToModelOptions(IMAGE_CATALOG, "dense-quant", SCHEMES, rows);
const name = (id: string, rows?: Record<string, boolean>) => listed(rows).find((o) => o.id === id)?.name;

test("on an RTX card the Z-Image-Turbo bitsandbytes row is the slow one, not the GGUF", () => {
  assert.equal(name("unsloth/Z-Image-Turbo", RTX), "Z-Image-Turbo (Fast FP8)");
  assert.equal(name("unsloth/Z-Image-Turbo-unsloth-bnb-4bit", RTX), "Z-Image-Turbo (Slow)");
  assert.equal(name("unsloth/Z-Image-Turbo-GGUF", RTX), "Z-Image-Turbo GGUF");
  assert.equal(name("unsloth/flux-3-image-klein-GGUF", RTX), "FLUX.3 Image Klein GGUF");
  assert.equal(name("unsloth/FLUX.2-klein-4B", RTX), "FLUX.2 klein 4B (Fast FP8)");
  assert.equal(name("unsloth/FLUX.2-klein-4B-GGUF", RTX), "FLUX.2 klein 4B GGUF");
  assert.equal(name("unsloth/MiniMax-H3-Image-GGUF", RTX), "MiniMax-H3-Image GGUF (Slow)");
});

test("a card the backend says nothing about keeps the labels it had", () => {
  assert.equal(name("unsloth/Z-Image-Turbo-GGUF"), "Z-Image-Turbo GGUF (Slow)");
  assert.equal(name("unsloth/Qwen-Image-2512-GGUF"), "Qwen-Image 2512 GGUF (Slow)");
  assert.ok(!name("unsloth/Z-Image-Turbo-unsloth-bnb-4bit")?.includes("Slow"));
});

test("a model whose only row is a GGUF is never called slow", () => {
  for (const [id, shown] of [
    ["unsloth/Z-Image-GGUF", "Z-Image GGUF"],
    ["unsloth/FLUX.2-klein-9B-GGUF", "FLUX.2 klein 9B GGUF"],
  ]) {
    assert.equal(name(id), shown);
  }
});

test("labels move no row, and the picker button reads like the row", () => {
  assert.deepEqual(listed(RTX).map((o) => o.id), listed().map((o) => o.id));
  for (const option of listed(RTX)) {
    if (!option.isGguf) continue;
    assert.equal(option.name, curatedRowLabelFor(option.id, IMAGE_CATALOG, "dense-quant", SCHEMES, RTX)?.name);
  }
});
