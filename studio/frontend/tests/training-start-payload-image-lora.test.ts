// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";

import type { SystemInfoResponse } from "../src/hooks/use-system.ts";
import type { TrainingConfigState } from "../src/features/training/types/config.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { validateTrainingConfig } = await import(
  "../src/features/training/lib/validation.ts"
);
const { showsImageLoraSwitches } = await import(
  "../src/features/training/lib/training-methods.ts"
);
const { serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);

// What the page holds once a vision preset is loaded and an image dataset is checked.
const configFor = (patch: Partial<TrainingConfigState>): TrainingConfigState => ({
  ...initialTrainingConfigState,
  modelType: "vision",
  selectedModel: "unsloth/gemma-3-4b-it",
  datasetSource: "huggingface",
  dataset: "unsloth/test",
  isVisionModel: true,
  isDatasetImage: true,
  trainingMethod: "lora",
  targetModules: ["all-linear"],
  finetuneVisionLayers: true,
  finetuneLanguageLayers: true,
  finetuneAttentionModules: true,
  finetuneMLPModules: true,
  ...patch,
});
const mlx = { device_backend: "mlx" } as SystemInfoResponse;
const targets = (patch: Partial<TrainingConfigState>, system?: SystemInfoResponse) =>
  buildTrainingStartPayload(configFor(patch), null, system).target_modules;
const errorKey = (patch: Partial<TrainingConfigState>, device = "cuda") =>
  validateTrainingConfig(configFor(patch), device, true).errorKey;
const SWITCHES = [
  "finetuneVisionLayers",
  "finetuneLanguageLayers",
  "finetuneAttentionModules",
  "finetuneMLPModules",
] as const;
const REFUSED = "studio.training.validation.imageLoraTargetRequired";

test("image LoRA with a switch off does not ask for all-linear", () => {
  assert.deepEqual(targets({}), ["all-linear"]);
  for (const trainingMethod of ["lora", "qlora"] as const) {
    for (const key of SWITCHES) {
      assert.deepEqual(targets({ trainingMethod, [key]: false }), [], key);
      assert.equal(errorKey({ trainingMethod, [key]: false }), null, key);
    }
  }
});

test("every other run keeps its target modules", () => {
  const off = { finetuneVisionLayers: false };
  const kept: Partial<TrainingConfigState>[] = [
    { targetModules: ["q_proj", "v_proj"] },
    { isDatasetImage: false },
    { isDatasetAudio: true },
    { modelFormat: "adapter" },
    { trainingMethod: "cpt" },
    { modelType: "embeddings" },
  ];
  for (const patch of kept) {
    const expected = patch.targetModules ?? ["all-linear"];
    assert.deepEqual(targets({ ...off, ...patch }), expected, JSON.stringify(patch));
  }
  assert.deepEqual(targets(off, mlx), ["all-linear"]);
});

test("image LoRA with nothing left to train is refused", () => {
  const noLayers = { finetuneVisionLayers: false, finetuneLanguageLayers: false };
  const noModules = { finetuneAttentionModules: false, finetuneMLPModules: false };
  for (const patch of [noLayers, noModules]) {
    assert.equal(errorKey(patch), REFUSED);
    assert.equal(errorKey({ ...patch, targetModules: ["q_proj"] }), REFUSED);
    assert.equal(errorKey({ ...patch, isDatasetImage: false }), null);
    assert.equal(errorKey({ ...patch, trainingMethod: "full" }), null);
    assert.notEqual(errorKey(patch, "mac"), REFUSED);
  }
});

test("the switches show only for the runs that read them", () => {
  const shown = (patch: Partial<TrainingConfigState>) =>
    showsImageLoraSwitches(configFor(patch));
  assert.equal(shown({}), true);
  assert.equal(shown({ trainingMethod: "qlora" }), true);
  assert.equal(shown({ trainingMethod: "cpt" }), false);
  assert.equal(shown({ modelType: "decision" }), false);
  assert.equal(shown({ isDatasetImage: false }), false);
});

test("an exported recipe keeps the list and the switches as they were", () => {
  const yaml = serializeConfigToYaml(configFor({ finetuneMLPModules: false }), true);
  assert.match(yaml, /all-linear/);
  assert.match(yaml, /finetune_mlp_modules: false/);
});

test("no preset sets all-linear beside a switch that is off", () => {
  const root = new URL(
    "../../backend/assets/configs/model_defaults/",
    import.meta.url,
  );
  const files = readdirSync(root, { recursive: true, encoding: "utf8" });
  const wrong = files
    .filter((file) => file.endsWith(".yaml"))
    .filter((file) => {
      const text = readFileSync(new URL(file, root), "utf8");
      return /all-linear/.test(text) && /finetune_\w+: false/i.test(text);
    });
  assert.ok(files.length > 20);
  assert.deepEqual(wrong, []);
});
