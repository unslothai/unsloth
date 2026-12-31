// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Embedding runs ignored the Warmup Steps setting: Start always sent a ratio of 0.03.

import assert from "node:assert/strict";
import test from "node:test";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { shownWarmupSteps } = await import(
  "../src/features/training/lib/embedding-warmup.ts"
);
const { serializeConfigToYaml, parseYamlConfig } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);

// What loading all-MiniLM-L6-v2 leaves: a ratio of 0.03 over 30 steps.
const PRESET: Partial<TrainingConfigState> = {
  ...initialTrainingConfigState,
  modelType: "embeddings",
  isEmbeddingModel: true,
  selectedModel: "unsloth/all-MiniLM-L6-v2",
  trainingMethod: "lora",
  maxSteps: 30,
  warmupSteps: 1,
};

function warmupSent(): [number | null, number | null] {
  const payload = buildTrainingStartPayload(
    useTrainingConfigStore.getState(),
    null,
  );
  return [payload.warmup_steps, payload.warmup_ratio];
}

test("an untouched preset keeps the ratio, also for a longer run", () => {
  useTrainingConfigStore.setState(PRESET);
  assert.deepEqual(warmupSent(), [null, 0.03]);
  assert.equal(shownWarmupSteps(useTrainingConfigStore.getState()), 1);

  useTrainingConfigStore.setState({ maxSteps: 1000 });
  assert.deepEqual(warmupSent(), [null, 0.03]);
  assert.equal(shownWarmupSteps(useTrainingConfigStore.getState()), 30);
});

test("the warmup steps the user picks are sent, zero included", () => {
  for (const steps of [0, 1, 7]) {
    useTrainingConfigStore.setState(PRESET);
    useTrainingConfigStore.getState().setWarmupSteps(steps);
    assert.deepEqual(warmupSent(), [steps, null]);
    assert.equal(shownWarmupSteps(useTrainingConfigStore.getState()), steps);
  }
});

test("an imported config decides, and an export holds the steps of the run", () => {
  useTrainingConfigStore.setState({ ...PRESET, maxSteps: 1000 });
  const exported = parseYamlConfig(
    serializeConfigToYaml(useTrainingConfigStore.getState(), false),
  );
  assert.equal(exported.training?.warmup_steps, 30);

  useTrainingConfigStore.setState(PRESET);
  useTrainingConfigStore.getState().applyConfigPatch({
    training: { max_steps: 100 },
  });
  assert.deepEqual(warmupSent(), [null, 0.03]);
  useTrainingConfigStore.getState().applyConfigPatch({
    training: { warmup_steps: 2 },
  });
  assert.deepEqual(warmupSent(), [2, null]);
  useTrainingConfigStore.getState().applyConfigPatch({
    training: { warmup_ratio: 0.1 },
  });
  assert.deepEqual(warmupSent(), [null, 0.1]);
});

test("an exported file read back starts the same run", () => {
  for (const [state, sent] of [
    [{ maxSteps: 1000 }, [30, null]],
    [{ maxSteps: 0, epochs: 2 }, [null, 0.03]],
    [{ maxSteps: 0, epochs: 2, warmupRatio: 0.1 }, [null, 0.1]],
    [{ maxSteps: 0, epochs: 2, warmupSteps: 7, warmupRatio: null }, [7, null]],
  ] as [Partial<TrainingConfigState>, unknown][]) {
    useTrainingConfigStore.setState({ ...PRESET, ...state });
    const file = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
    useTrainingConfigStore.setState(PRESET);
    useTrainingConfigStore.getState().applyConfigPatch(parseYamlConfig(file));
    assert.deepEqual(warmupSent(), sent);
  }
});

test("a duplicated run keeps its warmup", () => {
  for (const [recorded, sent] of [
    [{ warmup_steps: 0, warmup_ratio: null }, [0, null]],
    [{ warmup_steps: 7, warmup_ratio: null }, [7, null]],
    [{ warmup_steps: null, warmup_ratio: 0.03 }, [null, 0.03]],
  ]) {
    useTrainingConfigStore.getState().restoreRunConfig({
      model_name: "unsloth/all-MiniLM-L6-v2",
      training_type: "LoRA/QLoRA",
      is_embedding: true,
      max_steps: 30,
      ...recorded,
    });
    useTrainingConfigStore.setState({
      modelType: "embeddings",
      isEmbeddingModel: true,
    });
    assert.deepEqual(warmupSent(), sent);
  }
});

test("other models send their steps as before", () => {
  useTrainingConfigStore.setState({
    ...PRESET,
    modelType: "text",
    isEmbeddingModel: false,
    warmupSteps: 5,
  });
  assert.deepEqual(warmupSent(), [5, null]);
  assert.equal(shownWarmupSteps(useTrainingConfigStore.getState()), 5);
});
