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

const { usePlatformStore } = await import("./helpers/store-stubs/env.ts");

type Model = { type?: string; cached?: boolean; rate?: number; slow?: boolean; gb?: number };
const models: Record<string, Model> = {
  "org/hub": { rate: 1e-3 },
  "org/cached": { rate: 1e-3, cached: true },
  "org/vision": { type: "vision", rate: 1e-3, cached: true },
  "org/no-recipe": { cached: true },
  "org/second": { rate: 5e-5, cached: true },
  "org/embedding": { type: "embeddings", rate: 3e-5, cached: true },
  "org/uncached-embedding": { type: "embeddings", rate: 3e-5 },
  "org/audio": { type: "audio", rate: 4e-5 },
  "org/decision": { type: "decision", rate: 6e-5 },
  "org/huge": { rate: 1e-3, cached: true, gb: 500 },
  "org/slow": { rate: 7e-4, slow: true },
  "org/late-embedding": { type: "embeddings", rate: 3e-5, slow: true },
};
let answer = () => {};

setAuthFetchHandler(async (input) => {
  if (input === "/api/system/hardware") {
    return Response.json({ device_backend: "cuda", gpu: { vram_free_gb: 100 } });
  }
  const id = Object.keys(models).find((name) =>
    decodeURIComponent(input).includes(name),
  )!;
  const { type = "text", cached, rate, slow, gb = 1 } = models[id]!;
  if (slow) await new Promise<void>((resolve) => { answer = resolve; });
  return Response.json({
    id,
    model_type: type,
    is_vision: type === "vision",
    is_audio: type === "audio",
    is_embedding: type === "embeddings",
    is_lora: false,
    model_size_bytes: cached ? gb * 1024 ** 3 : null,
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

const settled = () => new Promise((resolve) => setTimeout(resolve, 20));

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

  for (const [model, recipeRate] of [
    ["org/embedding", 3e-5],
    ["org/uncached-embedding", 3e-5],
    ["org/audio", 4e-5],
    ["org/decision", 6e-5],
  ] as const) {
    test(`${method} moves to LoRA on ${model} and says so`, async () => {
      fresh();
      store.getState().setTrainingMethod(method);
      await pick(model);
      assert.equal(store.getState().trainingMethod, "lora");
      assert.equal(rate(), recipeRate);
      await settled();
      assert.equal(recordedToasts.length, 1);
      assert.match(recordedToasts[0]!.message, /→ LoRA/);
    });
  }

  test(`a rate typed for ${method} stays for every model, until Reset`, async () => {
    fresh();
    store.getState().setTrainingMethod(method);
    store.getState().setLearningRate(1e-5);
    await pick("org/hub");
    await pick("org/cached");
    assert.equal(rate(), 1e-5);
    store.getState().setTrainingMethod("lora");
    store.getState().setTrainingMethod(method);
    assert.equal(rate(), 1e-5);
    assert.deepEqual(recordedToasts, []);
    store.getState().resetToModelDefaults();
    await loaded("org/cached");
    assert.equal(rate(), 5e-6);
  });

  test(`${method} chosen and left again before the model answers gives its recipe rate`, async () => {
    fresh();
    await pick("org/second");
    store.getState().selectTrainingModel("org/slow", null);
    store.getState().setTrainingMethod(method);
    assert.equal(rate(), 5e-6);
    store.getState().setTrainingMethod("lora");
    answer();
    await loaded("org/slow");
    assert.equal(rate(), 7e-4);

    await pick("org/second");
    store.getState().selectTrainingModel("org/slow", null);
    store.getState().setTrainingMethod(method);
    answer();
    await loaded("org/slow");
    assert.equal(rate(), 5e-6);
    store.getState().setTrainingMethod("lora");
    assert.equal(rate(), 7e-4);
    await pick("org/hub");
    assert.deepEqual(recordedToasts, []);
  });

  test(`${method} chosen while a model that cannot run it loads moves to LoRA`, async () => {
    fresh();
    store.getState().selectTrainingModel("org/late-embedding", null);
    store.getState().setTrainingMethod(method);
    answer();
    await loaded("org/late-embedding");
    assert.equal(store.getState().trainingMethod, "lora");
    assert.equal(rate(), 3e-5);
    assert.equal(recordedToasts.length, 1);
  });

  test(`the hardware check runs again once ${method} is left`, async () => {
    fresh();
    store.getState().setTrainingMethod(method);
    await pick("org/huge");
    assert.equal(store.getState().trainingMethod, method);
    store.getState().setTrainingMethod("lora");
    await pick("org/cached");
    await pick("org/huge");
    assert.equal(store.getState().trainingMethod, "qlora");
    assert.equal(rate(), 1e-3);
  });

  test(`a duplicated ${method} run keeps its rate, and LoRA gets the recipe's`, async () => {
    fresh();
    store.getState().restoreRunConfig({
      model_name: "org/cached",
      training_type: method === "grpo" ? "GRPO" : "LoRA/QLoRA",
      rl_method: method === "grpo" ? "grpo" : "dpo",
      learning_rate: 2e-5,
    });
    await loaded("org/cached");
    assert.equal(store.getState().trainingMethod, method);
    assert.equal(rate(), 2e-5);
    store.getState().setTrainingMethod("lora");
    assert.equal(rate(), 1e-3);
  });

  test(`${method} moves to LoRA on a GGUF model and says so`, async () => {
    fresh();
    store.getState().setTrainingMethod(method);
    store.getState().selectTrainingModel("org/hub", null, { modelFormat: "gguf" });
    await loaded("org/hub");
    assert.equal(store.getState().trainingMethod, "lora");
    assert.equal(rate(), 1e-3);
    assert.equal(recordedToasts.length, 1);
  });
}

test("an imported rate is used, and a typed one stays when the file has none", async () => {
  fresh();
  store.getState().setTrainingMethod("preference");
  await pick("org/hub");
  store.getState().setLearningRate(1e-5);
  store.getState().applyConfigPatch({ training: { max_steps: 12 } });
  assert.equal(rate(), 1e-5);
  store.getState().applyConfigPatch({ training: { learning_rate: 3e-5 } });
  assert.equal(rate(), 3e-5);
});

for (const [host, platform] of [
  ["a Mac", { deviceType: "mac" }],
  ["a host without a GPU", { cpuTrainingHost: true }],
] as const) {
  test(`${host} moves a preference run to LoRA, once the server has said so`, async () => {
    try {
      fresh();
      usePlatformStore.setState({ ...platform, fetched: false });
      store.getState().setTrainingMethod("preference");
      await pick("org/hub");
      assert.equal(store.getState().trainingMethod, "preference");
      usePlatformStore.setState({ fetched: true });
      await pick("org/cached");
      assert.equal(store.getState().trainingMethod, "lora");
      assert.equal(rate(), 1e-3);
      assert.equal(recordedToasts.length, 1);
    } finally {
      usePlatformStore.setState({ deviceType: null, fetched: true, cpuTrainingHost: false });
    }
  });
}

test("of two models picked quickly, the second one counts", async () => {
  fresh();
  await pick("org/hub");
  store.getState().setTrainingMethod("preference");
  store.getState().selectTrainingModel("org/late-embedding", null);
  const answerFirst = answer;
  await pick("org/second");
  answerFirst();
  await settled();
  assert.equal(store.getState().trainingMethod, "preference");
  assert.equal(rate(), 5e-6);
  assert.deepEqual(recordedToasts, []);
});

test("a rate typed for a preference run is named when a model replaces it with its LoRA rate", async () => {
  fresh();
  store.getState().setTrainingMethod("preference");
  await pick("org/hub");
  store.getState().setLearningRate(1e-5);
  await pick("org/uncached-embedding");
  assert.equal(rate(), 3e-5);
  assert.equal(recordedToasts.length, 2);
});
