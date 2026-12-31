// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";
registerStoreStubResolver();
installLocalStorageFake();
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { recordedToasts } = await import("./helpers/store-stubs/toast.ts");
const { useTrainingConfigStore: store } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);

type Model = { type?: string; cached?: boolean; rate?: number };
const models: Record<string, Model> = {
  "org/hub": { rate: 1e-3 },
  "org/cached": { rate: 1e-3, cached: true },
  "org/vision": { type: "vision", rate: 1e-3, cached: true },
  "org/no-recipe": { cached: true },
  "org/second": { rate: 5e-5, cached: true },
  "org/embedding": { type: "embeddings", rate: 3e-5, cached: true },
};

setAuthFetchHandler((input) => {
  if (input === "/api/system/hardware") {
    return Response.json({ device_backend: "cuda", gpu: { vram_free_gb: 100 } });
  }
  const id = Object.keys(models).find((name) =>
    decodeURIComponent(input).includes(name),
  )!;
  const { type = "text", cached, rate } = models[id]!;
  return Response.json({
    id,
    model_type: type,
    is_vision: type === "vision",
    is_audio: false,
    is_embedding: type === "embeddings",
    is_lora: false,
    model_size_bytes: cached ? 1024 ** 3 : null,
    config: {
      training: {
        max_steps: 30,
        packing: false,
        train_on_completions: true,
        ...(rate ? { learning_rate: rate } : {}),
      },
    },
  });
});

async function pick(name: string) {
  store.getState().selectTrainingModel(name, null);
  await loaded(name);
}

async function loaded(name: string) {
  for (let i = 0; i < 200; i++) {
    const state = store.getState();
    if (state.modelDefaultsAppliedFor === name && !state.isLoadingModelDefaults) {
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  assert.fail(`model defaults for ${name} never applied: ${store.getState().modelDefaultsError}`);
}

function fresh() {
  store.getState().reset();
  recordedToasts.length = 0;
}

const started = () => buildTrainingStartPayload(store.getState(), null);
const rate = () => Number(started().learning_rate);

for (const method of ["preference", "grpo"] as const) {
  for (const model of ["org/hub", "org/cached", "org/vision", "org/no-recipe"]) {
    test(`${method} picked before ${model} starts the same run as after it`, async () => {
      fresh();
      await pick(model);
      store.getState().setTrainingMethod(method);
      const modelFirst = started();
      fresh();
      store.getState().setTrainingMethod(method);
      await pick(model);
      assert.equal(store.getState().trainingMethod, method);
      assert.equal(rate(), 5e-6);
      assert.deepEqual(started(), modelFirst);
    });
  }

  test(`${method} survives a reset to the model's defaults`, async () => {
    fresh();
    await pick("org/cached");
    store.getState().setTrainingMethod(method);
    store.getState().setLearningRate(1e-5);
    store.getState().resetToModelDefaults();
    await loaded("org/cached");
    assert.equal(store.getState().trainingMethod, method);
    assert.equal(rate(), 5e-6);
  });

  test(`${method} stays for the next model, and LoRA gets that model's rate back`, async () => {
    fresh();
    store.getState().setTrainingMethod(method);
    await pick("org/cached");
    await pick("org/second");
    assert.equal(store.getState().trainingMethod, method);
    assert.equal(rate(), 5e-6);
    store.getState().setTrainingMethod("lora");
    assert.equal(rate(), 5e-5);
    await pick("org/hub");
    assert.equal(rate(), 1e-3);
    assert.deepEqual(recordedToasts, []);
  });

  test(`${method} still gives way to LoRA on a model that cannot run it`, async () => {
    fresh();
    store.getState().setTrainingMethod(method);
    await pick("org/embedding");
    assert.equal(store.getState().trainingMethod, "lora");
    assert.equal(rate(), 3e-5);
  });
}

test("a rate typed for a preference run is named when the next model replaces it", async () => {
  fresh();
  store.getState().setTrainingMethod("preference");
  await pick("org/hub");
  store.getState().setLearningRate(1e-5);
  await pick("org/cached");
  assert.equal(rate(), 5e-6);
  assert.equal(recordedToasts.length, 1);
});
