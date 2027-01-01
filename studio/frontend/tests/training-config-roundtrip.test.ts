// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import type { BackendModelConfig } from "../src/features/training/api/models-api.ts";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const yaml = await import("js-yaml");
const { useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { parseYamlConfig, serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { mapBackendModelConfigToTrainingPatch } = await import(
  "../src/features/training/lib/model-defaults.ts"
);
const { evalStepsFromField } = await import(
  "../src/features/training/lib/eval-steps-field.ts"
);
const { mergeTrainingConfig, partializeTrainingConfig } = await import(
  "../src/features/training/stores/training-config-persistence.ts"
);

const TUNED_MODEL_CONFIG = new URL(
  "../../backend/assets/configs/model_defaults/llama/unsloth_Llama-3.2-1B-Instruct.yaml",
  import.meta.url,
);

function seedTunedModelDefaults(): void {
  const config = yaml.load(
    readFileSync(TUNED_MODEL_CONFIG, "utf8"),
  ) as BackendModelConfig;
  useTrainingConfigStore.setState(mapBackendModelConfigToTrainingPatch(config));
}

/** userEditRevision is edit bookkeeping, not config, so it is excluded. */
function snapshot(): Record<string, unknown> {
  const state = useTrainingConfigStore.getState() as unknown as Record<
    string,
    unknown
  >;
  return Object.fromEntries(
    Object.entries(state).filter(
      ([key, value]) =>
        typeof value !== "function" && key !== "userEditRevision",
    ),
  );
}

function keysChangedBy(action: () => void): string[] {
  const before = snapshot();
  action();
  const after = snapshot();
  return Object.keys(after).filter(
    (key) => !Object.is(after[key], before[key]),
  );
}

function importConfig(text: string): void {
  useTrainingConfigStore.getState().applyConfigPatch(parseYamlConfig(text));
}

test("a partial import patches only the keys the file names", () => {
  seedTunedModelDefaults();

  const changed = keysChangedBy(() =>
    importConfig("training:\n  max_seq_length: 4096\n"),
  );

  assert.deepEqual(
    changed,
    ["contextLength"],
    "a file naming one key must not reset the selected model's other tuned values",
  );
  assert.equal(useTrainingConfigStore.getState().contextLength, 4096);
});

test("a tuned model recipe survives an unrelated import", () => {
  seedTunedModelDefaults();
  const tuned = snapshot();

  assert.equal(tuned.learningRate, 2e-5);
  assert.equal(tuned.batchSize, 1);
  assert.equal(tuned.optimizerType, "adamw_torch");
  assert.equal(tuned.lrSchedulerType, "cosine");
  assert.equal(tuned.trainOnCompletions, true);
  assert.equal(tuned.loraAlpha, 16);

  importConfig("lora:\n  lora_r: 64\n");

  const after = useTrainingConfigStore.getState();
  assert.equal(after.loraRank, 64, "the imported key applies");
  assert.equal(after.learningRate, 2e-5);
  assert.equal(after.batchSize, 1);
  assert.equal(after.optimizerType, "adamw_torch");
  assert.equal(after.lrSchedulerType, "cosine");
  assert.equal(after.trainOnCompletions, true);
  assert.equal(after.loraAlpha, 16);
});

test("gradient_checkpointing is read from a YAML boolean as well as a string", () => {
  seedTunedModelDefaults();
  assert.equal(
    useTrainingConfigStore.getState().gradientCheckpointing,
    "unsloth",
    "the shipped config asks for Unsloth checkpointing",
  );

  importConfig("training:\n  gradient_checkpointing: false\n");
  assert.equal(useTrainingConfigStore.getState().gradientCheckpointing, "none");

  importConfig("training:\n  gradient_checkpointing: true\n");
  assert.equal(useTrainingConfigStore.getState().gradientCheckpointing, "true");

  importConfig("training:\n  gradient_checkpointing: unsloth\n");
  assert.equal(
    useTrainingConfigStore.getState().gradientCheckpointing,
    "unsloth",
  );
});

test("a quoted checkpointing value means what the trainer says it means", () => {
  // trainer.py accepts all these spellings of off.
  for (const off of ["false", '"false"', "'0'", "no", "OFF", '" none "']) {
    seedTunedModelDefaults();
    importConfig(`training:\n  gradient_checkpointing: ${off}\n`);
    assert.equal(
      useTrainingConfigStore.getState().gradientCheckpointing,
      "none",
      off,
    );
  }
  for (const on of ['"true"', "'1'", "yes", "TRUE"]) {
    seedTunedModelDefaults();
    importConfig(`training:\n  gradient_checkpointing: ${on}\n`);
    assert.equal(
      useTrainingConfigStore.getState().gradientCheckpointing,
      "true",
      on,
    );
  }
  for (const ignored of ['""', '"   "', "maybe", "[]"]) {
    seedTunedModelDefaults();
    importConfig(`training:\n  gradient_checkpointing: ${ignored}\n`);
    assert.equal(
      useTrainingConfigStore.getState().gradientCheckpointing,
      "unsloth",
      ignored,
    );
  }
});

test("a blank number is treated as absent, not as zero", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({
    epochs: 5,
    warmupSteps: 7,
    embeddingLearningRate: 4e-5,
  });

  importConfig(
    'training:\n  num_epochs: ""\n  warmup_steps: "   "\n  embedding_learning_rate: ""\n',
  );

  const after = useTrainingConfigStore.getState();
  assert.equal(after.epochs, 5);
  assert.equal(after.warmupSteps, 7);
  assert.equal(after.embeddingLearningRate, 4e-5);

  importConfig('training:\n  embedding_learning_rate: "not-a-number"\n');
  assert.equal(useTrainingConfigStore.getState().embeddingLearningRate, 4e-5);

  importConfig("training:\n  num_epochs: 0\n");
  assert.equal(
    useTrainingConfigStore.getState().epochs,
    0,
    "a real 0 still applies; only the blank is ignored",
  );

  importConfig("training:\n  embedding_learning_rate: null\n");
  assert.equal(useTrainingConfigStore.getState().embeddingLearningRate, null);
});

test("saving and reloading a config keeps the logging settings", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({
    enableWandb: true,
    wandbProject: "my-project",
    enableTensorboard: true,
    tensorboardDir: "my-runs",
    logFrequency: 25,
  });

  const saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);

  useTrainingConfigStore.setState({
    enableWandb: false,
    wandbProject: "",
    enableTensorboard: false,
    tensorboardDir: "",
    logFrequency: 1,
  });
  importConfig(saved);

  const after = useTrainingConfigStore.getState();
  assert.equal(after.enableWandb, true);
  assert.equal(after.wandbProject, "my-project");
  assert.equal(after.enableTensorboard, true);
  assert.equal(after.tensorboardDir, "my-runs");
  assert.equal(after.logFrequency, 25);
});

test("saving and reloading a config keeps the embedding learning rate", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({ embeddingLearningRate: 3e-5 });

  const saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);

  useTrainingConfigStore.setState({ embeddingLearningRate: null });
  importConfig(saved);
  assert.equal(useTrainingConfigStore.getState().embeddingLearningRate, 3e-5);

  // null means "derive it", distinct from an absent key.
  useTrainingConfigStore.setState({ embeddingLearningRate: null });
  const clearedSave = serializeConfigToYaml(
    useTrainingConfigStore.getState(),
    false,
  );
  useTrainingConfigStore.setState({ embeddingLearningRate: 9e-5 });
  importConfig(clearedSave);
  assert.equal(useTrainingConfigStore.getState().embeddingLearningRate, null);
});

test("a file with no embedding learning rate leaves the current one alone", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({ embeddingLearningRate: 4e-5 });

  importConfig("training:\n  max_seq_length: 4096\n");
  assert.equal(useTrainingConfigStore.getState().embeddingLearningRate, 4e-5);
});

test("saving and reloading a config keeps the early stopping patience", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({ evalSteps: 0.1, earlyStoppingPatience: 4 });

  const saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);

  useTrainingConfigStore.setState({ earlyStoppingPatience: 0 });
  importConfig(saved);
  assert.equal(useTrainingConfigStore.getState().earlyStoppingPatience, 4);

  // A file from before the setting existed leaves the current value alone.
  importConfig("training:\n  eval_steps: 0.1\n");
  assert.equal(useTrainingConfigStore.getState().earlyStoppingPatience, 4);
});

test("saving and reloading a config keeps the GGUF int8 base choice", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({ ggufInt8Base: "on" });
  const saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
  useTrainingConfigStore.setState({ ggufInt8Base: "auto" });
  importConfig(saved);
  assert.equal(useTrainingConfigStore.getState().ggufInt8Base, "on");

  importConfig("training:\n  gguf_int8_base: maybe\n");
  assert.equal(useTrainingConfigStore.getState().ggufInt8Base, "on");
  importConfig("training:\n  gguf_int8_base: OFF\n");
  assert.equal(useTrainingConfigStore.getState().ggufInt8Base, "off");
});

test("saving and reloading a config keeps the LoRA base precision and QAT scheme", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({ loraBasePrecision: "fp8_lora", qatScheme: "none" });
  let saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
  useTrainingConfigStore.setState({ loraBasePrecision: "default" });
  importConfig(saved);
  assert.equal(useTrainingConfigStore.getState().loraBasePrecision, "fp8_lora");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "none");

  useTrainingConfigStore.setState({ loraBasePrecision: "default", qatScheme: "int8-int4" });
  saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
  useTrainingConfigStore.setState({ qatScheme: "none" });
  importConfig(saved);
  assert.equal(useTrainingConfigStore.getState().qatScheme, "int8-int4");
  assert.equal(useTrainingConfigStore.getState().loraBasePrecision, "default");

  importConfig("training:\n  lora_base_precision: fp16\n  qat_scheme: int2\n");
  assert.equal(useTrainingConfigStore.getState().loraBasePrecision, "default");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "int8-int4");
  importConfig("training:\n  qat_scheme: null\n");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "none");
  importConfig("training:\n  lora_base_precision: NVFP4\n  qat_scheme: int4\n");
  assert.equal(useTrainingConfigStore.getState().loraBasePrecision, "nvfp4");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "none");
  importConfig("training:\n  qat_scheme: int4\n");
  assert.equal(useTrainingConfigStore.getState().loraBasePrecision, "default");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "int4");
  importConfig("training:\n  lora_base_precision: mxfp4\n");
  assert.equal(useTrainingConfigStore.getState().loraBasePrecision, "mxfp4");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "none");
  importConfig("training:\n  qat_scheme: int4\n  full_finetuning_precision: INT8\n");
  assert.equal(useTrainingConfigStore.getState().fullFinetuningPrecision, "int8");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "none");
  importConfig("training:\n  full_finetuning_precision: fp4\n");
  assert.equal(useTrainingConfigStore.getState().fullFinetuningPrecision, "int8");
  importConfig("training:\n  full_finetuning_precision: default\n  qat_scheme: int4\n");
  assert.equal(useTrainingConfigStore.getState().fullFinetuningPrecision, "default");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "int4");
  useTrainingConfigStore.setState({ fullFinetuningPrecision: "int8", qatScheme: "none" });
  const savedInt8 = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
  useTrainingConfigStore.setState({ fullFinetuningPrecision: "default" });
  importConfig(savedInt8);
  assert.equal(useTrainingConfigStore.getState().fullFinetuningPrecision, "int8");
  useTrainingConfigStore.setState({ fullFinetuningPrecision: "default", qatScheme: "int4" });
  useTrainingConfigStore.getState().setFullFinetuningPrecision("int8");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "none");
  useTrainingConfigStore.getState().setQatScheme("int8");
  assert.equal(useTrainingConfigStore.getState().fullFinetuningPrecision, "default");
});

test("saving and reloading a config keeps the QAT distillation weight", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({ loraBasePrecision: "default", qatScheme: "int4", qatDistill: 0 });
  let saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
  assert.match(saved, /qat_distill: 0\n/);
  // A plain-QAT file loaded over a form with distillation on turns it back off.
  useTrainingConfigStore.setState({ qatDistill: 0.5 });
  importConfig(saved);
  assert.equal(useTrainingConfigStore.getState().qatDistill, 0);
  useTrainingConfigStore.getState().setQatDistill(0.35);
  saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
  assert.match(saved, /qat_distill: 0\.35/);
  useTrainingConfigStore.setState({ qatDistill: 0 });
  importConfig(saved);
  assert.equal(useTrainingConfigStore.getState().qatDistill, 0.35);
  importConfig("training:\n  qat_distill: 2\n");
  assert.equal(useTrainingConfigStore.getState().qatDistill, 0.35);
  importConfig("training:\n  qat_distill: null\n");
  assert.equal(useTrainingConfigStore.getState().qatDistill, 0);
  const store = useTrainingConfigStore.getState();
  store.setQatDistill(3);
  assert.equal(useTrainingConfigStore.getState().qatDistill, 1);
  store.setQatDistill(-1);
  assert.equal(useTrainingConfigStore.getState().qatDistill, 0);
});

test("a low-bit base and QAT turn each other off", () => {
  const store = useTrainingConfigStore.getState();
  store.setQatScheme("fp8-int4");
  store.setLoraBasePrecision("mxfp4");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "none");
  store.setQatScheme("int4");
  assert.equal(useTrainingConfigStore.getState().loraBasePrecision, "default");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "int4");
  store.setLoraBasePrecision("default");
  assert.equal(useTrainingConfigStore.getState().qatScheme, "int4");
});

test("saving and reloading a config keeps optimizer state offload and background checkpoint saves", () => {
  seedTunedModelDefaults();
  useTrainingConfigStore.setState({ offloadOptimizerState: true, asyncCheckpoint: true });
  const saved = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
  useTrainingConfigStore.setState({ offloadOptimizerState: false, asyncCheckpoint: false });
  importConfig(saved);
  assert.equal(useTrainingConfigStore.getState().offloadOptimizerState, true);
  assert.equal(useTrainingConfigStore.getState().asyncCheckpoint, true);

  importConfig("training:\n  offload_optimizer_state: maybe\n  async_checkpoint: 1\n");
  assert.equal(useTrainingConfigStore.getState().offloadOptimizerState, true);
  assert.equal(useTrainingConfigStore.getState().asyncCheckpoint, true);
  importConfig("training:\n  offload_optimizer_state: false\n  async_checkpoint: false\n");
  assert.equal(useTrainingConfigStore.getState().offloadOptimizerState, false);
  assert.equal(useTrainingConfigStore.getState().asyncCheckpoint, false);
});

test("a recipe and a saved draft keep Eval Steps 1 from the field apart from an older 1", () => {
  const store = useTrainingConfigStore.getState();
  for (const stored of [evalStepsFromField(1), 1]) {
    store.setEvalSteps(stored);
    const recipe = serializeConfigToYaml(useTrainingConfigStore.getState(), false);
    const draft = JSON.stringify(
      partializeTrainingConfig(useTrainingConfigStore.getState()),
    );

    store.setEvalSteps(0);
    const reloaded = mergeTrainingConfig(
      JSON.parse(draft),
      useTrainingConfigStore.getState(),
    );
    assert.equal(reloaded.evalSteps, stored);

    importConfig(recipe);
    assert.equal(useTrainingConfigStore.getState().evalSteps, stored);
  }
});
