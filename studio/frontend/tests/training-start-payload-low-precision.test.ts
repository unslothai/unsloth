// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The LoRA base precision and QAT scheme reach /api/train/start, replace the 4-bit load, and go out
// as off wherever the backend would refuse them (MLX, CPU, GGUF files, embedding / decision / audio).

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";
import type { SystemInfoResponse } from "../src/hooks/use-system.ts";

registerBundlerResolver();
const {
  buildTrainingStartPayload,
  lowPrecisionPayload,
  lowPrecisionSupported,
} = await import("../src/features/training/api/mappers.ts");
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);

const CONFIG = {
  ...initialTrainingConfigState,
  modelType: "text",
  selectedModel: "unsloth/Qwen3-0.6B",
  trainingMethod: "qlora",
  datasetSource: "huggingface",
  dataset: "unsloth/test",
} as TrainingConfigState;

function system(
  device_backend: SystemInfoResponse["device_backend"],
): SystemInfoResponse {
  return {
    status: "ready",
    device_backend,
    gpu: { devices: [] },
  } as unknown as SystemInfoResponse;
}

const CUDA = system("cuda");

test("defaults send today's request", () => {
  assert.equal(initialTrainingConfigState.loraBasePrecision, "default");
  assert.equal(initialTrainingConfigState.qatScheme, "none");
  const payload = buildTrainingStartPayload(CONFIG, null, CUDA);
  assert.equal(payload.lora_base_precision, "default");
  assert.equal(payload.qat_scheme, null);
  assert.equal(payload.load_in_4bit, true);
});

test("a low-bit base replaces the QLoRA load", () => {
  for (const precision of [
    "fp8",
    "fp8_block",
    "fp8_lora",
    "nvfp4",
    "mxfp4",
  ] as const) {
    const payload = buildTrainingStartPayload(
      { ...CONFIG, loraBasePrecision: precision },
      null,
      CUDA,
    );
    assert.equal(payload.lora_base_precision, precision);
    assert.equal(payload.qat_scheme, null);
    assert.equal(payload.load_in_4bit, false, precision);
  }
});

test("QAT loads 16-bit, also for a full finetune, and yields to a low-bit base", () => {
  let payload = buildTrainingStartPayload(
    { ...CONFIG, qatScheme: "int4" },
    null,
    CUDA,
  );
  assert.equal(payload.qat_scheme, "int4");
  assert.equal(payload.load_in_4bit, false);
  payload = buildTrainingStartPayload(
    {
      ...CONFIG,
      trainingMethod: "full",
      qatScheme: "fp8-fp8",
      loraBasePrecision: "fp8",
    },
    null,
    CUDA,
  );
  assert.equal(payload.training_type, "Full Finetuning");
  assert.equal(payload.lora_base_precision, "default");
  assert.equal(payload.qat_scheme, "fp8-fp8");
  payload = buildTrainingStartPayload(
    { ...CONFIG, qatScheme: "int4", loraBasePrecision: "nvfp4" },
    null,
    CUDA,
  );
  assert.equal(payload.lora_base_precision, "nvfp4");
  assert.equal(payload.qat_scheme, null);
});

test("hidden wherever the backend refuses them, and sent as off there", () => {
  const set = {
    ...CONFIG,
    loraBasePrecision: "fp8_lora",
    qatScheme: "none",
  } as TrainingConfigState;
  for (const backend of ["cuda", "rocm", "xpu"] as const) {
    assert.equal(lowPrecisionSupported(set, system(backend)), true, backend);
  }
  assert.equal(lowPrecisionSupported(set, null), true);
  const refused: [
    string,
    Partial<TrainingConfigState>,
    SystemInfoResponse,
    boolean,
  ][] = [
    ["mlx", {}, system("mlx"), false],
    ["cpu", {}, system("cpu"), false],
    ["cpu training host", {}, CUDA, true],
    ["embedding", { isEmbeddingModel: true }, CUDA, false],
    ["audio", { isAudioModel: true }, CUDA, false],
    ["decision", { modelType: "decision" }, CUDA, false],
    [
      "gguf",
      {
        trainingGguf: {
          model: "unsloth/Qwen3-0.6B",
          file: "q.gguf",
          quant: "Q4_K_M",
        },
      },
      CUDA,
      false,
    ],
  ];
  for (const [name, patch, host, cpu] of refused) {
    const config = { ...set, ...patch } as TrainingConfigState;
    assert.equal(lowPrecisionSupported(config, host, cpu), false, name);
    assert.deepEqual(
      lowPrecisionPayload(config, host, cpu),
      { lora_base_precision: "default", qat_scheme: null },
      name,
    );
  }
  const mac = buildTrainingStartPayload(set, null, system("mlx"));
  assert.equal(mac.lora_base_precision, "default");
  assert.equal(mac.load_in_4bit, true);
  // A GGUF picked for another model does not hide it.
  const other = {
    ...set,
    trainingGguf: { model: "unsloth/other", file: "q.gguf", quant: null },
  } as TrainingConfigState;
  assert.equal(lowPrecisionSupported(other, CUDA), true);
});
