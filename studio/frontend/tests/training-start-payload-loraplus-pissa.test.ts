// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";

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
const { serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { isTrainingLoraVariantSupportedOnDevice } = await import(
  "../src/features/training/lib/training-methods.ts"
);

function configFor(patch: Partial<TrainingConfigState>): TrainingConfigState {
  return {
    ...initialTrainingConfigState,
    modelType: "text",
    selectedModel: "unsloth/gemma-3-270m-it",
    datasetSource: "huggingface",
    dataset: "unsloth/test",
    trainingMethod: "lora",
    ...patch,
  };
}

const payloadFor = (patch: Partial<TrainingConfigState>) =>
  buildTrainingStartPayload(configFor(patch), null);

test("LoRA+ and PiSSA are off by default", () => {
  assert.equal(initialTrainingConfigState.loraPlusRatio, null);
  const payload = payloadFor({});
  assert.equal(payload.loraplus_lr_ratio, null);
  assert.equal(payload.use_pissa, false);
});

test("a LoRA+ ratio is sent for LoRA", () => {
  assert.equal(payloadFor({ loraPlusRatio: 16 }).loraplus_lr_ratio, 16);
});

test("a LoRA+ ratio is sent for QLoRA", () => {
  assert.equal(
    payloadFor({ loraPlusRatio: 16, trainingMethod: "qlora" })
      .loraplus_lr_ratio,
    16,
  );
});

test("full finetuning never sends a LoRA+ ratio", () => {
  assert.equal(
    payloadFor({ loraPlusRatio: 16, trainingMethod: "full" }).loraplus_lr_ratio,
    null,
  );
});

test("embedding runs never send a LoRA+ ratio", () => {
  assert.equal(
    payloadFor({ loraPlusRatio: 16, modelType: "embeddings" })
      .loraplus_lr_ratio,
    null,
  );
});

test("the PiSSA variant sends use_pissa and no other variant", () => {
  const payload = payloadFor({ loraVariant: "pissa" });
  assert.equal(payload.use_pissa, true);
  assert.equal(payload.use_rslora, false);
  assert.equal(payload.use_loftq, false);
  assert.equal(payload.use_dora, false);
  assert.equal(payloadFor({ loraVariant: "dora" }).use_pissa, false);
});

test("validation refuses PiSSA on QLoRA and an out-of-range LoRA+ ratio", () => {
  const ok = (patch: Partial<TrainingConfigState>) =>
    validateTrainingConfig(configFor(patch), "cuda", true);
  assert.equal(ok({ loraVariant: "pissa" }).errorKey, null);
  assert.equal(
    ok({ loraVariant: "pissa", trainingMethod: "qlora" }).errorKey,
    "studio.params.pissaNeeds16bit",
  );
  assert.equal(ok({ loraPlusRatio: 16 }).errorKey, null);
  for (const bad of [0, -2, 2000, Number.NaN]) {
    assert.equal(
      ok({ loraPlusRatio: bad }).errorKey,
      "studio.training.validation.loraPlusRatioRange",
    );
  }
});

test("PiSSA is not offered on Apple Silicon", () => {
  assert.equal(
    isTrainingLoraVariantSupportedOnDevice("pissa", "lora", "mac"),
    false,
  );
  assert.equal(
    isTrainingLoraVariantSupportedOnDevice("pissa", "lora", "cuda"),
    true,
  );
});

test("YAML carries both settings", () => {
  const yaml = serializeConfigToYaml(
    configFor({ loraVariant: "pissa", loraPlusRatio: 8 }),
    false,
  );
  assert.match(yaml, /use_pissa: true/);
  assert.match(yaml, /loraplus_lr_ratio: 8/);
});
