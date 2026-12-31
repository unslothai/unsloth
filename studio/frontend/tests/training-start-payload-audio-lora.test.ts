// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";
import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

installLocalStorageFake();
registerStoreStubResolver();
const { useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { validateTrainingConfig } = await import(
  "../src/features/training/lib/validation.ts"
);
const { showsAudioLoraSwitch, showsImageLoraSwitches } = await import(
  "../src/features/training/lib/training-methods.ts"
);
const { parseYamlConfig, serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);

// What the page holds once Gemma 4 E2B is loaded and a dataset with images and audio is checked.
const configFor = (patch: Partial<TrainingConfigState>): TrainingConfigState => ({
  ...initialTrainingConfigState,
  modelType: "vision",
  selectedModel: "unsloth/gemma-4-E2B-it",
  datasetSource: "huggingface",
  dataset: "unsloth/test",
  isVisionModel: true,
  isAudioModel: true,
  isAudioInputModel: true,
  isDatasetImage: true,
  isDatasetAudio: true,
  trainingMethod: "lora",
  targetModules: ["all-linear"],
  finetuneVisionLayers: true,
  finetuneLanguageLayers: true,
  finetuneAudioLayers: true,
  finetuneAttentionModules: true,
  finetuneMLPModules: true,
  ...patch,
});
const payload = (patch: Partial<TrainingConfigState>, onMac = false) =>
  buildTrainingStartPayload(configFor(patch), null, null, false, onMac);
const errorKey = (patch: Partial<TrainingConfigState>, device = "cuda") =>
  validateTrainingConfig(configFor(patch), device, true).errorKey;
const AUDIO_ONLY = { isDatasetImage: false };
const SWITCHES = [
  "finetuneVisionLayers",
  "finetuneLanguageLayers",
  "finetuneAudioLayers",
  "finetuneAttentionModules",
  "finetuneMLPModules",
] as const;
const REFUSED = "studio.training.validation.audioLoraTargetRequired";

test("an untouched audio run asks for the same layers as before", () => {
  for (const patch of [{}, AUDIO_ONLY]) {
    assert.deepEqual(payload(patch).target_modules, ["all-linear"]);
    assert.equal(payload(patch).finetune_audio_layers, true);
  }
  const leaves = ["q_proj", "v_proj"];
  assert.deepEqual(payload({ targetModules: leaves }).target_modules, leaves);
});

test("with a switch off the list is left to the switches", () => {
  for (const key of SWITCHES) {
    const sent = payload({ [key]: false });
    assert.deepEqual(sent.target_modules, [], key);
    assert.equal(sent.finetune_audio_layers, key !== "finetuneAudioLayers");
    assert.equal(errorKey({ [key]: false }), null, key);
  }
  // Audio alone: the vision switch is hidden, so it changes nothing.
  assert.deepEqual(
    payload({ ...AUDIO_ONLY, finetuneVisionLayers: false }).target_modules,
    ["all-linear"],
  );
  assert.deepEqual(
    payload({ ...AUDIO_ONLY, finetuneAudioLayers: false }).target_modules,
    [],
  );
  assert.deepEqual(
    payload({ finetuneAudioLayers: false, targetModulesTyped: true }).target_modules,
    ["all-linear"],
  );
});

test("the audio switch shows only with an audio tower and audio data", () => {
  const shown = (patch: Partial<TrainingConfigState>, onMac = false) =>
    showsAudioLoraSwitch(configFor(patch), onMac);
  assert.equal(shown({}), true);
  assert.equal(shown(AUDIO_ONLY), true);
  assert.equal(shown({ ...AUDIO_ONLY, isVisionModel: false }), true);
  assert.equal(showsImageLoraSwitches(configFor(AUDIO_ONLY)), false);
  for (const patch of [
    { isDatasetAudio: false },
    { isAudioInputModel: false },
    { trainingMethod: "cpt" },
    { trainingMethod: "full" },
    { modelType: "decision" },
  ] as Partial<TrainingConfigState>[]) {
    assert.equal(shown(patch), false, JSON.stringify(patch));
    assert.equal(payload(patch).finetune_audio_layers, null, JSON.stringify(patch));
  }
  // MLX trains no LoRA on the audio tower.
  assert.equal(shown({}, true), false);
  assert.equal(payload({ finetuneAudioLayers: false }, true).finetune_audio_layers, null);
  assert.deepEqual(
    payload({ finetuneAudioLayers: false }, true).target_modules,
    ["all-linear"],
  );
});

test("audio LoRA with nothing left to train is refused", () => {
  const noLayers = {
    finetuneVisionLayers: false,
    finetuneLanguageLayers: false,
    finetuneAudioLayers: false,
  };
  assert.equal(errorKey(noLayers), REFUSED);
  assert.equal(errorKey({ ...noLayers, finetuneAudioLayers: true }), null);
  assert.equal(errorKey({ ...noLayers, finetuneVisionLayers: true }), null);
  // No images, so vision layers would learn nothing.
  assert.equal(
    errorKey({ ...AUDIO_ONLY, ...noLayers, finetuneVisionLayers: true }),
    REFUSED,
  );
  assert.equal(
    errorKey({ finetuneAttentionModules: false, finetuneMLPModules: false }),
    REFUSED,
  );
});

const store = () => useTrainingConfigStore.getState();
const start = () => buildTrainingStartPayload(store(), null);

test("recipes keep the audio switch, and older ones train the audio tower", () => {
  useTrainingConfigStore.setState(configFor({ finetuneAudioLayers: false }));
  const yaml = serializeConfigToYaml(store(), true);
  assert.match(yaml, /finetune_audio_layers: false/);
  useTrainingConfigStore.setState(configFor({}));
  store().applyConfigPatch(parseYamlConfig(yaml));
  assert.equal(start().finetune_audio_layers, false);
  assert.deepEqual(start().target_modules, []);
  store().applyConfigPatch(
    parseYamlConfig("lora:\n  target_modules: [all-linear]\n  finetune_language_layers: true\n"),
  );
  assert.equal(start().finetune_audio_layers, true);
  assert.deepEqual(start().target_modules, ["all-linear"]);
  const image = configFor({ isDatasetAudio: false });
  assert.doesNotMatch(serializeConfigToYaml(image, true), /finetune_audio_layers/);
});

test("a run started again keeps its audio switch", () => {
  const again = (config: Record<string, unknown>) => {
    store().restoreRunConfig({
      model_name: "unsloth/gemma-4-E2B-it",
      training_type: "LoRA/QLoRA",
      finetune_language_layers: true,
      ...config,
    });
    const { isVisionModel, isAudioInputModel, isDatasetImage, isDatasetAudio } = configFor({});
    useTrainingConfigStore.setState({
      isVisionModel,
      isAudioInputModel,
      isDatasetImage,
      isDatasetAudio,
    });
    return [start().target_modules, start().finetune_audio_layers];
  };
  assert.deepEqual(again({ target_modules: null, finetune_audio_layers: false }), [[], false]);
  assert.deepEqual(again({ target_modules: ["all-linear"] }), [["all-linear"], true]);
});

test("an imported all-linear wins until the audio switch is used", () => {
  useTrainingConfigStore.setState(configFor({}));
  store().applyConfigPatch(
    parseYamlConfig("lora:\n  target_modules: [all-linear]\n  finetune_audio_layers: false\n"),
  );
  assert.equal(store().finetuneAudioLayers, false);
  assert.deepEqual(start().target_modules, ["all-linear"]);
  store().setFinetuneAudioLayers(true);
  store().setFinetuneAudioLayers(false);
  assert.deepEqual(start().target_modules, []);
  assert.equal(start().finetune_audio_layers, false);
});

test("a recipe with only the audio switch off replaces a list picked earlier", () => {
  useTrainingConfigStore.setState(configFor({ finetuneAudioLayers: false }));
  const save = (onMac = false) => serializeConfigToYaml(store(), true, true, onMac);
  const yaml = save();
  assert.match(yaml, /target_modules: \[\]/);
  assert.match(save(true), /all-linear/);
  for (const targetModules of [["all-linear"], ["q_proj"]]) {
    useTrainingConfigStore.setState(configFor({ targetModules, targetModulesTyped: true }));
    store().applyConfigPatch(parseYamlConfig(yaml));
    assert.deepEqual(start().target_modules, []);
    assert.equal(start().finetune_audio_layers, false);
  }
  store().setFinetuneAudioLayers(true);
  assert.deepEqual(start().target_modules, ["all-linear"]);
  assert.match(save(), /all-linear/);
});
