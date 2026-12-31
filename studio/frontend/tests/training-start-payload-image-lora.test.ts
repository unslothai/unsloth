// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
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
const { showsImageLoraSwitches } = await import(
  "../src/features/training/lib/training-methods.ts"
);
const { parseYamlConfig, serializeConfigToYaml } = await import(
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
const targets = (patch: Partial<TrainingConfigState>, onMac = false) =>
  buildTrainingStartPayload(configFor(patch), null, null, false, onMac).target_modules;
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
    { targetModulesTyped: true },
  ];
  for (const patch of kept) {
    const expected = patch.targetModules ?? ["all-linear"];
    assert.deepEqual(targets({ ...off, ...patch }), expected, JSON.stringify(patch));
  }
  assert.deepEqual(targets(off, true), ["all-linear"]);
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

const store = () => useTrainingConfigStore.getState();
const start = () => buildTrainingStartPayload(store(), null).target_modules;

test("an imported all-linear wins until a switch is used", () => {
  useTrainingConfigStore.setState(configFor({}));
  store().applyConfigPatch(
    parseYamlConfig("lora:\n  target_modules: [all-linear]\n  finetune_mlp_modules: false\n"),
  );
  assert.equal(store().finetuneMLPModules, false);
  assert.deepEqual(start(), ["all-linear"]);
  store().setFinetuneLanguageLayers(false);
  store().setFinetuneVisionLayers(false);
  assert.deepEqual(start(), []);
  assert.equal(validateTrainingConfig(store(), "cuda", true).errorKey, REFUSED);
  store().applyConfigPatch({ lora: { target_modules: ["all-linear"] } });
  assert.equal(validateTrainingConfig(store(), "cuda", true).errorKey, null);
});

test("a run started again keeps the list it was started with", () => {
  store().restoreRunConfig({
    model_name: "unsloth/gemma-3-4b-it",
    training_type: "LoRA/QLoRA",
    target_modules: ["all-linear"],
    finetune_vision_layers: false,
  });
  useTrainingConfigStore.setState({ isVisionModel: true, isDatasetImage: true });
  assert.equal(store().finetuneVisionLayers, false);
  assert.deepEqual(start(), ["all-linear"]);
});

test("an image run whose switches chose the layers starts again with those switches", () => {
  const again = (config: Record<string, unknown>) => {
    store().restoreRunConfig({
      model_name: "unsloth/gemma-3-4b-it",
      training_type: "LoRA/QLoRA",
      is_dataset_image: true,
      target_modules: [],
      ...config,
    });
    useTrainingConfigStore.setState({ isVisionModel: true, isDatasetImage: true });
    return start();
  };
  assert.deepEqual(again({ finetune_vision_layers: false }), []);
  store().setFinetuneVisionLayers(true);
  assert.deepEqual(start(), ["all-linear"]);
  assert.deepEqual(again({ target_modules: ["q_proj"], finetune_vision_layers: false }), ["q_proj"]);
  assert.notDeepEqual(again({ is_dataset_image: false }), ["all-linear"]);
  again({ training_type: "Full Finetuning" });
  assert.notDeepEqual(store().targetModules, ["all-linear"]);
});

test("a draft from before typed lists were marked keeps an imported all-linear", async () => {
  const { mergeTrainingConfig, partializeTrainingConfig } = await import(
    "../src/features/training/stores/training-config-persistence.ts"
  );
  // As v0.1.944-beta saved it: no targetModulesTyped, no finetuneAudioLayers.
  const { targetModulesTyped: _typed, finetuneAudioLayers: _audio, ...saved } = partializeTrainingConfig({
    ...store(),
    ...configFor({
      modelDefaultsAppliedFor: "unsloth/gemma-3-4b-it",
      advancedSettingsBaseline: { targetModules: ["q_proj", "k_proj"] },
      finetuneAttentionModules: false,
      finetuneMLPModules: false,
    }),
  }) as Partial<TrainingConfigState>;
  const reopen = (patch: Partial<TrainingConfigState>) => {
    const draft = JSON.parse(JSON.stringify({ ...saved, ...patch }));
    useTrainingConfigStore.setState(mergeTrainingConfig(draft, store()));
    useTrainingConfigStore.setState({ isVisionModel: true, isDatasetImage: true });
    return validateTrainingConfig(store(), "cuda", true).errorKey ?? start();
  };
  useTrainingConfigStore.setState(configFor({}));
  for (const trainingMethod of ["lora", "qlora"] as const) {
    assert.deepEqual(reopen({ trainingMethod }), ["all-linear"]);
  }
  store().setFinetuneVisionLayers(false);
  assert.equal(validateTrainingConfig(store(), "cuda", true).errorKey, REFUSED);
  // The list of the preset, before or after continued pretraining: the switches decide.
  const on = { finetuneAttentionModules: true };
  for (const targetModules of [["all-linear"], ["all-linear", "embed_tokens", "lm_head"]]) {
    assert.deepEqual(reopen({ ...on, advancedSettingsBaseline: { targetModules } }), []);
  }
  assert.deepEqual(reopen({ ...on, advancedSettingsBaseline: null }), []);
  assert.deepEqual(reopen({ ...on, targetModulesTyped: false }), []);
});

test("a list picked for continued pretraining does not count as picked for LoRA", () => {
  useTrainingConfigStore.setState(
    configFor({ trainingMethod: "cpt", finetuneVisionLayers: false, targetModulesTyped: false }),
  );
  store().setTargetModules(["q_proj"]);
  assert.equal(store().targetModulesTyped, false);
  useTrainingConfigStore.setState({ trainingMethod: "lora" });
  store().setTargetModules(["all-linear"]);
  assert.deepEqual(start(), ["all-linear"]);
});

test("a saved recipe trains the same layers when it is opened again", () => {
  const save = (onMac = false) => serializeConfigToYaml(store(), true, true, onMac);
  useTrainingConfigStore.setState(configFor({ finetuneMLPModules: false, targetModulesTyped: false }));
  const yaml = save();
  assert.match(yaml, /target_modules: \[\]/);
  assert.match(save(true), /all-linear/);
  for (const targetModules of [["all-linear"], ["q_proj"]]) {
    useTrainingConfigStore.setState(configFor({ targetModules, targetModulesTyped: true }));
    store().applyConfigPatch(parseYamlConfig(yaml));
    assert.equal(store().finetuneMLPModules, false);
    assert.deepEqual(start(), []);
  }
  store().setFinetuneMLPModules(true);
  assert.deepEqual(start(), ["all-linear"]);
  assert.match(save(), /all-linear/);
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
