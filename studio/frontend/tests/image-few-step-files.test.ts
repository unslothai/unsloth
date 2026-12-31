// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { defaultsFor, defaultsKeyFor } from "../src/features/images/image-generation-defaults.ts";
import { seedServerRecipes } from "./helpers/media-recipes.ts";

seedServerRecipes();

const EDIT = "lightx2v/Qwen-Image-Edit-2511-Lightning";
const T2I = "lightx2v/Qwen-Image-2512-Lightning";

const FILES: Array<[string, string, number, number]> = [
  [EDIT, "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_4steps_v1.0.safetensors", 4, 1],
  [EDIT, "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors", 8, 1],
  [T2I, "qwen_image_2512_fp8_e4m3fn_scaled_4steps_v1.0.safetensors", 4, 1],
  ["/models/x", "qwen-image-edit-2509-lightning-4steps-251115.safetensors", 4, 1],
  ["/models/x", "Qwen-Image-merged-8-step.safetensors", 8, 1],
  [EDIT, "qwen_image_edit_2511_lightning_merge.safetensors", 6, 1],
  [EDIT, "qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors", 40, 4],
  [T2I, "qwen_image_2512_fp8_e4m3fn_scaled.safetensors", 50, 4],
  ["chatrlabs/Qwen-Image-2.1-Omni", "qwen-image-2.1-step90000-Q8_0.gguf", 25, 1],
  ["me/Qwen-Image", "qwen-image-lora-merge-step2500.safetensors", 20, 4],
  ["me/Qwen-Image", "qwen-image-merge-v2-step2500.safetensors", 20, 4],
  ["me/Qwen-Image", "qwen-image-merge-epoch-3-step-120.safetensors", 20, 4],
  ["me/Qwen-Image", "qwen-image-v1.4-steps.safetensors", 20, 4],
  ["unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf", 40, 4],
];

test("a Qwen-Image file with a speed LoRA inside opens with the steps its name states and no guidance", () => {
  for (const [repo, file, steps, guidance] of FILES) {
    assert.deepEqual(defaultsFor(defaultsKeyFor(repo, null, file)), { steps, guidance }, file);
  }
});
