// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after, beforeEach } from "node:test";

import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { countNonDefaultAdvancedSettings } = await import(
  "../src/features/studio/wizard/advanced-settings-summary.ts"
);

const MODEL = "org/gemma";
// Values that differ from Studio's generic ones, so a dropped recipe shows.
const RECIPE = {
  training: {
    max_steps: 30,
    num_epochs: 0,
    learning_rate: 0.001,
    batch_size: 2,
    gradient_accumulation_steps: 4,
    warmup_steps: 7,
    max_seq_length: 4096,
    weight_decay: 0.05,
  },
  lora: { lora_r: 24, lora_alpha: 48, target_modules: ["q_proj", "v_proj"] },
};

let answers: (() => void)[] = [];
let modelSize: number | null = null;

setAuthFetchHandler((input) => {
  if (input === "/api/system/hardware") {
    return Response.json({
      device_backend: "cuda",
      gpu: { vram_free_gb: 80 },
    });
  }
  if (!input.startsWith("/api/models/config/")) {
    return new Response("{}", { status: 404 });
  }
  return new Promise<Response>((resolve) => {
    answers.push(() =>
      resolve(
        Response.json({
          id: MODEL,
          config: RECIPE,
          is_vision: false,
          is_embedding: false,
          is_audio: false,
          audio_type_known: true,
          is_lora: false,
          model_type: "text",
          model_size_bytes: modelSize,
          max_position_embeddings: 131072,
        }),
      ),
    );
  });
});
after(() => setAuthFetchHandler(null));

const store = () => useTrainingConfigStore.getState();

async function tick(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 5));
}

async function answer(): Promise<void> {
  for (const send of answers.splice(0)) send();
  for (let attempt = 0; attempt < 200; attempt += 1) {
    const { isLoadingModelDefaults, isCheckingVision } = store();
    if (!isLoadingModelDefaults && !isCheckingVision) return;
    await tick();
  }
  throw new Error("model defaults did not settle");
}

async function pick(): Promise<void> {
  store().selectTrainingModel(MODEL, "text");
  await tick();
}

beforeEach(() => {
  answers = [];
  modelSize = null;
  store().reset();
});

function recipeValues() {
  const state = store();
  return {
    maxSteps: state.maxSteps,
    learningRate: state.learningRate,
    batchSize: state.batchSize,
    gradientAccumulation: state.gradientAccumulation,
    warmupSteps: state.warmupSteps,
    contextLength: state.contextLength,
    weightDecay: state.weightDecay,
    loraRank: state.loraRank,
    loraAlpha: state.loraAlpha,
    targetModules: state.targetModules,
  };
}

let changedSettings = 0;

async function untouched() {
  await pick();
  await answer();
  const values = recipeValues();
  changedSettings = countNonDefaultAdvancedSettings(store());
  store().reset();
  return values;
}

test("a setting typed while the model loads stays, and the others get the model's values", async () => {
  const recipe = await untouched();
  assert.equal(recipe.learningRate, 0.001);
  assert.equal(recipe.batchSize, 2);

  await pick();
  store().setMaxSteps(4);
  await answer();

  assert.deepEqual(recipeValues(), { ...recipe, maxSteps: 4 });
  assert.equal(countNonDefaultAdvancedSettings(store()), changedSettings);
});

test("each setting is kept on its own", async () => {
  const recipe = await untouched();
  const edits: [keyof typeof recipe, () => void, unknown][] = [
    ["learningRate", () => store().setLearningRate(5e-5), 5e-5],
    ["batchSize", () => store().setBatchSize(1), 1],
    ["warmupSteps", () => store().setWarmupSteps(3), 3],
    ["contextLength", () => store().setContextLength(512), 512],
    ["loraRank", () => store().setLoraRank(64), 64],
    ["targetModules", () => store().setTargetModules(["o_proj"]), ["o_proj"]],
  ];
  for (const [key, edit, value] of edits) {
    store().reset();
    await pick();
    edit();
    await answer();
    assert.deepEqual(recipeValues(), { ...recipe, [key]: value }, key);
  }
  assert.equal(store().targetModulesTyped, true);
});

test("epochs typed while the model loads are not switched off by its Max Steps", async () => {
  store().setMaxSteps(0);
  await pick();
  store().setEpochs(2);
  await answer();
  assert.equal(store().epochs, 2);
  assert.equal(store().maxSteps, 0);
  assert.equal(store().batchSize, 2);
});

test("a method picked while the model loads keeps the model's recipe", async () => {
  const recipe = await untouched();
  modelSize = 1024 ** 3;
  await pick();
  store().setTrainingMethod("qlora");
  await answer();
  assert.equal(store().trainingMethod, "qlora");
  assert.deepEqual(recipeValues(), recipe);

  store().reset();
  await pick();
  store().setTrainingMethod("full");
  await answer();
  assert.equal(store().trainingMethod, "full");
  assert.equal(store().batchSize, 2);
  assert.equal(store().learningRate, 2e-5);
});

test("a typed learning rate survives the method picked for this GPU", async () => {
  modelSize = 1024 ** 3;
  await pick();
  store().setLearningRate(5e-5);
  await answer();
  assert.equal(store().trainingMethod, "lora");
  assert.equal(store().learningRate, 5e-5);
  store().setTrainingMethod("full");
  assert.equal(store().learningRate, 5e-5);
});

test("a second request for the same pick keeps what was typed before it", async () => {
  await pick();
  store().setBatchSize(1);
  store().setTrainingMethod("qlora");
  modelSize = 1024 ** 3;
  // The model turns out to be on this disk: the page asks once more.
  store().setSelectedModelCacheReference(MODEL, {
    localPath: "/cache/org/gemma",
    modelFormat: null,
  });
  await answer();
  assert.equal(store().batchSize, 1);
  assert.equal(store().learningRate, 0.001);
  assert.equal(store().maxSteps, 30);
  assert.equal(store().trainingMethod, "qlora");
});

test("a recipe imported while the model loads is not changed by the answer", async () => {
  await pick();
  store().applyConfigPatch({
    training: { max_steps: 11, learning_rate: 3e-4 },
  });
  const imported = recipeValues();
  await answer();
  assert.deepEqual(recipeValues(), imported);
  assert.equal(store().maxSteps, 11);
});

test("the next model still replaces the settings of this one", async () => {
  await pick();
  store().setMaxSteps(4);
  await answer();
  store().selectTrainingModel("org/other", "text");
  await tick();
  await answer();
  assert.equal(store().maxSteps, 30);
});
