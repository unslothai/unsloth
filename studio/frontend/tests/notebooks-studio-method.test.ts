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

const {
  applyNotebookStudioMethod,
  deviceSupportsNotebook,
  studioSupportsNotebook,
} = await import("../src/features/notebook/notebook-studio-support.ts");
const { useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);

type Entry = import("../src/features/notebook/notebooks-lib.ts").NotebookCatalogEntry;

function notebook(fields: Partial<Entry>): Entry {
  return {
    id: "x",
    title: "x",
    notebook_file: "x.ipynb",
    category: "sft",
    featured: false,
    studio_model: null,
    colab_url: "",
    github_url: "",
    ...fields,
  };
}

test("RL recipes open in Studio only with a method and a model", () => {
  assert.equal(studioSupportsNotebook(notebook({ category: "grpo" })), false);
  assert.equal(
    studioSupportsNotebook(notebook({ category: "grpo", studio_model: "m" })),
    false,
  );
  assert.equal(
    studioSupportsNotebook(
      notebook({ category: "grpo", studio_model: "m", studio_method: "grpo" }),
    ),
    true,
  );
  assert.equal(studioSupportsNotebook(notebook({ category: "sft" })), true);
});

test("Studio's GRPO and preference training is GPU-only, so not on a Mac", () => {
  const rl = notebook({ category: "grpo", studio_model: "m", studio_method: "dpo" });
  assert.equal(deviceSupportsNotebook(rl, "mac"), false);
  assert.equal(deviceSupportsNotebook(rl, "linux"), true);
  assert.equal(deviceSupportsNotebook(rl, "windows"), true);
});

function resetStore(selectedModel: string, isLoadingModelDefaults: boolean): void {
  useTrainingConfigStore.setState({
    selectedModel,
    isLoadingModelDefaults,
    trainingMethod: "qlora",
  });
}

test("the method lands after the model's defaults finish loading", () => {
  resetStore("unsloth/Qwen2.5-3B-Instruct", true);
  applyNotebookStudioMethod("grpo");
  assert.equal(useTrainingConfigStore.getState().trainingMethod, "qlora");
  // The defaults' own method pick arrives first, then the notebook's method wins.
  useTrainingConfigStore.setState({ trainingMethod: "lora", isLoadingModelDefaults: false });
  assert.equal(useTrainingConfigStore.getState().trainingMethod, "grpo");
});

test("a preference recipe sets the preference method and clears the loss type", () => {
  resetStore("unsloth/llama-3-8b-bnb-4bit", false);
  useTrainingConfigStore.getState().setPreference({ method: "dpo", lossType: "ipo" });
  applyNotebookStudioMethod("orpo");
  const state = useTrainingConfigStore.getState();
  assert.equal(state.trainingMethod, "preference");
  assert.equal(state.preference.method, "orpo");
  assert.equal(state.preference.lossType, null);
});

test("picking another model before the defaults land drops the pending method", () => {
  resetStore("unsloth/Phi-4", true);
  applyNotebookStudioMethod("grpo");
  useTrainingConfigStore.setState({ selectedModel: "other/model" });
  useTrainingConfigStore.setState({ isLoadingModelDefaults: false });
  assert.equal(useTrainingConfigStore.getState().trainingMethod, "qlora");
});
