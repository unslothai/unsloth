// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { DiffusionLoraInfo } from "../src/features/images/api.ts";
import { defaultsFor } from "../src/features/images/image-generation-defaults.ts";
import { loraPresetRecipe, namedLoraRecipe, pickRecipe } from "../src/features/images/lib/lora-preset.ts";
import { readSrcAsync } from "./helpers/kit.ts";

const NAMES: Array<[string, number, number]> = [
  ["qwen_image_2.1_turbo_lora_avg_rank_178_bf16", 8, 1],
  ["krea2_turbo_lora_rank_64_bf16", 8, 0],
  ["someone/loras:files/krea2_turbo_lora_rank_64_bf16.safetensors", 8, 0],
  ["Wuli-art/Qwen-Image-2512-Turbo-LoRA:Wuli-Qwen-Image-2512-Turbo-LoRA-4steps-V1.0-bf16.safetensors", 4, 1],
  ["Viggle/Qwen-Image-2.1-viggle-turbo:Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r128.safetensors", 6, 1],
  ["PrunaAI/P-Q-Image-2.1:p_q_image_2.1_5_steps_v0.1.safetensors", 5, 1],
  ["lvladikov/Krea2-Turbo-Distill-4step-LoRA", 4, 0],
  ["linoyts/Qwen-Image-2.1-DMD2-2steps:pytorch_lora_weights.safetensors", 2, 1],
  ["Qwen-Image-Lightning-4steps-251115", 4, 1],
];

const NO_RECIPE = [
  "",
  "krea/Krea-2-LoRA-retroanime",
  "rockerBOO/Krea-2-Turbo-LoRA-Low-Mottle",
  "ostris/krea2_turbo_training_adapter:krea2_turbo_training_adapter_v1.safetensors",
  "me/qwen-image-2512-turbo-lora-r16",
  "my-krea-2-step-3000",
  "my_krea_2_steps_3000",
  "qwen-image-style-v2-step2500",
  "qwen_image_style_8_steps_3000",
  "ByteDance/Hyper-SD:Hyper-FLUX.1-dev-8steps-lora.safetensors",
  "me/flux-hq-image-8steps-lora",
  "alibaba-pai/Z-Image-Fun-Lora-Distill:Z-Image-Fun-Lora-Distill-8-Steps-2603.safetensors",
];

test("a speed LoRA's name sets its steps and turns guidance off", () => {
  for (const [name, steps, guidance] of NAMES) assert.deepEqual(namedLoraRecipe(name), { steps, guidance }, name);
});

test("other LoRAs keep the model's recipe", () => {
  const model = defaultsFor("krea/Krea-2-Raw");
  for (const id of NO_RECIPE) {
    assert.equal(namedLoraRecipe(id), null, id);
    assert.deepEqual(pickRecipe(model, [{ id }], []), model, id);
  }
});

test("a muted speed LoRA does not set the steps of a picked model", () => {
  const model = { steps: 50, guidance: 4 };
  const muted = { id: "Qwen-Image-Lightning-4steps", weight: 0 };
  assert.deepEqual(pickRecipe(model, [muted], []), model);
  assert.deepEqual(pickRecipe(model, [muted, { id: "Qwen-Image-8steps", weight: 1 }], []), { steps: 8, guidance: 1 });
});

test("a local file is read by its name, and a listed recipe wins over the name", () => {
  const row: DiffusionLoraInfo = {
    id: "Qwen-Image-2.1-turbo-6step-1a2b3c4d",
    display_name: "Qwen-Image-2.1-turbo-6step",
    source: "local",
    format: "safetensors",
    families: [],
    size_bytes: 1,
    weight_default: 1,
  };
  assert.deepEqual(loraPresetRecipe([row], [row]), { steps: 6, guidance: 1 });
  const listed = { ...row, recommended_steps: 5, recommended_guidance: 2 };
  assert.deepEqual(loraPresetRecipe([row], [listed]), { steps: 5, guidance: 2 });
});

test("a typed id sets the recipe once, when the field is left with another id", async () => {
  const page = await readSrcAsync("features/images/images-page.tsx");
  assert.match(page, /if \(typedLoraId\.current !== sel\.id\) applyLoraRecipe\(sel\);/);
  assert.equal(page.split("applyLoraRecipe(").length, 3);
});
