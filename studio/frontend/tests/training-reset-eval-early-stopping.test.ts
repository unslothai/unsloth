// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { after } from "node:test";

import type { BackendModelConfig } from "../src/features/training/api/models-api.ts";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const yaml = await import("js-yaml");
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);

const QWEN = "unsloth/Qwen3-0.6B";
const qwenRecipe = yaml.load(
  readFileSync(
    new URL(
      "../../backend/assets/configs/model_defaults/qwen/unsloth_Qwen3-0.6B.yaml",
      import.meta.url,
    ),
    "utf8",
  ),
) as BackendModelConfig;

function serveRecipe(model: string, config: BackendModelConfig) {
  setAuthFetchHandler(() =>
    Response.json({
      id: model,
      config,
      is_vision: false,
      is_embedding: false,
      is_audio: false,
      audio_type_known: true,
      is_lora: false,
      model_type: "text",
      model_size_bytes: null,
      max_position_embeddings: 40960,
    }),
  );
}

async function settle(model: string): Promise<void> {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    const state = useTrainingConfigStore.getState();
    if (!state.isLoadingModelDefaults && state.modelDefaultsAppliedFor === model) {
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error("model defaults did not settle");
}

async function selectModel(
  model: string,
  config: BackendModelConfig,
  dataset: Record<string, unknown>,
) {
  useTrainingConfigStore.getState().reset();
  serveRecipe(model, config);
  useTrainingConfigStore.getState().selectTrainingModel(model, "text");
  await settle(model);
  useTrainingConfigStore.setState(dataset);
}

async function resetRecipe(model: string) {
  useTrainingConfigStore.getState().resetToModelDefaults();
  await settle(model);
}

function payload() {
  return buildTrainingStartPayload(useTrainingConfigStore.getState(), null);
}

function evalFields(p: ReturnType<typeof payload>) {
  return {
    eval_steps: p.eval_steps,
    early_stopping_patience: p.early_stopping_patience,
    batch_size: p.batch_size,
    max_steps: p.max_steps,
  };
}

after(() => setAuthFetchHandler(null));

test("reset to defaults returns evaluation and patience to the pristine recipe", async () => {
  await selectModel(QWEN, qwenRecipe, {
    datasetSource: "huggingface",
    dataset: "unsloth/alpaca-cleaned",
    datasetSplit: "train",
  });
  const pristine = evalFields(payload());

  const store = useTrainingConfigStore.getState();
  store.setBatchSize(4);
  store.setMaxSteps(77);
  store.setEvalSteps(0.1);
  store.setEarlyStoppingPatience(2);
  assert.notDeepEqual(evalFields(payload()), pristine);

  await resetRecipe(QWEN);
  assert.deepEqual(evalFields(payload()), pristine);
});

test("reset keeps the chosen eval split and its default evaluation", async () => {
  await selectModel(QWEN, qwenRecipe, {
    datasetSource: "huggingface",
    dataset: "unsloth/alpaca-cleaned",
    datasetSplit: "train",
  });
  useTrainingConfigStore.getState().setDatasetEvalSplit("test");
  const pristine = evalFields(payload());
  assert.equal(pristine.eval_steps, 0.1);

  useTrainingConfigStore.getState().setEvalSteps(0.05);
  useTrainingConfigStore.getState().setEarlyStoppingPatience(3);

  await resetRecipe(QWEN);
  assert.equal(useTrainingConfigStore.getState().datasetEvalSplit, "test");
  assert.deepEqual(evalFields(payload()), pristine);
});

test("reset keeps an uploaded eval file and its default evaluation", async () => {
  await selectModel(QWEN, qwenRecipe, {
    datasetSource: "upload",
    dataset: null,
    uploadedFile: "train.jsonl",
  });
  useTrainingConfigStore.getState().setUploadedEvalFile("eval.jsonl");
  useTrainingConfigStore.getState().setEvalSteps(0.3);

  await resetRecipe(QWEN);
  assert.equal(useTrainingConfigStore.getState().uploadedEvalFile, "eval.jsonl");
  assert.equal(payload().eval_steps, 0.1);
});

test("reset keeps evaluation off while streaming evaluates on the train split", async () => {
  await selectModel(QWEN, qwenRecipe, {
    datasetSource: "huggingface",
    dataset: "unsloth/alpaca-cleaned",
    datasetSplit: "train",
    datasetEvalSplit: "train",
    datasetStreaming: true,
    evalSteps: 0,
  });

  await resetRecipe(QWEN);
  assert.equal(useTrainingConfigStore.getState().datasetStreaming, true);
  assert.equal(payload().eval_steps, 0);
});

test("a recipe's own evaluation default still wins on reset", async () => {
  const recipe = { training: { eval_steps: 5, max_steps: 60 } };
  await selectModel("unsloth/whisper-large-v3", recipe, {
    datasetSource: "huggingface",
    dataset: "example/speech",
    datasetSplit: "train",
  });
  useTrainingConfigStore.getState().setEvalSteps(0.2);
  useTrainingConfigStore.getState().setEarlyStoppingPatience(4);

  await resetRecipe("unsloth/whisper-large-v3");
  assert.equal(useTrainingConfigStore.getState().evalSteps, 5);
  assert.equal(useTrainingConfigStore.getState().earlyStoppingPatience, 0);
});
