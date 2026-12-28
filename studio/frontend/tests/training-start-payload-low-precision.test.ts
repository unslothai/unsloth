// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";
import type { SystemInfoResponse } from "../src/hooks/use-system.ts";

registerBundlerResolver();
const {
  buildTrainingStartPayload,
  clampQatDistill,
  int8FullFinetuningSupported,
  lowPrecisionPayload,
  loraPrecisionRefusal,
  lowPrecisionSupported,
  qatDistillAllowed,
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
    "fp8_block_experts",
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

test("QAT distillation is sent only for LoRA with a QAT scheme, and null when off", () => {
  assert.equal(initialTrainingConfigState.qatDistill, 0);
  assert.equal(buildTrainingStartPayload(CONFIG, null, CUDA).qat_distill, null);
  const qad = { ...CONFIG, qatScheme: "int4", qatDistill: 0.25 } as TrainingConfigState;
  assert.equal(qatDistillAllowed(qad), true);
  let payload = buildTrainingStartPayload(qad, null, CUDA);
  assert.equal(payload.qat_scheme, "int4");
  assert.equal(payload.qat_distill, 0.25);
  assert.equal(
    buildTrainingStartPayload({ ...qad, trainingMethod: "lora" }, null, CUDA)
      .qat_distill,
    0.25,
  );
  assert.equal(
    buildTrainingStartPayload({ ...qad, qatDistill: 1 }, null, CUDA).qat_distill,
    1,
  );
  // An explicit 0 stays null: the request then reads exactly as before the field existed.
  assert.equal(
    buildTrainingStartPayload({ ...qad, qatDistill: 0 }, null, CUDA).qat_distill,
    null,
  );
  const off: [string, Partial<TrainingConfigState>][] = [
    ["no QAT scheme", { qatScheme: "none" }],
    ["full finetuning", { trainingMethod: "full" }],
    ["low-bit LoRA base wins over QAT", { loraBasePrecision: "nvfp4" }],
  ];
  for (const [name, patch] of off) {
    payload = buildTrainingStartPayload(
      { ...qad, ...patch } as TrainingConfigState,
      null,
      CUDA,
    );
    assert.equal(payload.qat_distill, null, name);
  }
  assert.equal(qatDistillAllowed({ ...qad, qatScheme: "none" }), false);
  assert.equal(qatDistillAllowed({ ...qad, trainingMethod: "full" }), false);
  assert.equal(
    buildTrainingStartPayload(qad, null, system("mlx")).qat_distill,
    null,
  );
  assert.equal(clampQatDistill(1.7), 1);
  assert.equal(clampQatDistill(-0.2), 0);
  assert.equal(clampQatDistill(Number.NaN), 0);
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
      {
        lora_base_precision: "default",
        qat_scheme: null,
        qat_distill: null,
        full_finetuning_precision: "default",
      },
      name,
    );
  }
  const mac = buildTrainingStartPayload(set, null, system("mlx"));
  assert.equal(mac.lora_base_precision, "default");
  assert.equal(mac.load_in_4bit, true);
  const other = {
    ...set,
    trainingGguf: { model: "unsloth/other", file: "q.gguf", quant: null },
  } as TrainingConfigState;
  assert.equal(lowPrecisionSupported(other, CUDA), true);
});

const INT8_HOST = {
  ...system("cuda"),
  int8_full_finetuning: true,
} as SystemInfoResponse;
const FULL = { ...CONFIG, trainingMethod: "full" } as TrainingConfigState;

test("INT8 full finetuning is sent only for a full finetune on a host that reports it", () => {
  assert.equal(initialTrainingConfigState.fullFinetuningPrecision, "default");
  assert.equal(
    buildTrainingStartPayload(FULL, null, INT8_HOST).full_finetuning_precision,
    "default",
  );
  const int8 = { ...FULL, fullFinetuningPrecision: "int8" } as TrainingConfigState;
  const payload = buildTrainingStartPayload(int8, null, INT8_HOST);
  assert.equal(payload.training_type, "Full Finetuning");
  assert.equal(payload.full_finetuning_precision, "int8");
  assert.equal(payload.lora_base_precision, "default");
  assert.equal(payload.qat_scheme, null);
  assert.equal(payload.load_in_4bit, false);
  // QAT replaces the same Linear layers: the int8 choice wins, QAT is not sent with it.
  assert.equal(
    buildTrainingStartPayload({ ...int8, qatScheme: "int4" }, null, INT8_HOST)
      .qat_scheme,
    null,
  );
  const hidden: [string, TrainingConfigState, SystemInfoResponse | null, boolean][] = [
    ["LoRA", { ...int8, trainingMethod: "lora" } as TrainingConfigState, INT8_HOST, false],
    ["QLoRA", { ...int8, trainingMethod: "qlora" } as TrainingConfigState, INT8_HOST, false],
    ["backend without the key", int8, CUDA, false],
    ["unknown host", int8, null, false],
    ["ROCm", int8, { ...system("rocm"), int8_full_finetuning: false } as SystemInfoResponse, false],
    ["Mac", int8, { ...system("mlx"), int8_full_finetuning: true } as SystemInfoResponse, false],
    ["CPU training host", int8, INT8_HOST, true],
    ["audio", { ...int8, isAudioModel: true } as TrainingConfigState, INT8_HOST, false],
  ];
  for (const [name, config, host, cpu] of hidden) {
    assert.equal(int8FullFinetuningSupported(config, host, cpu), false, name);
    assert.equal(
      lowPrecisionPayload(config, host, cpu).full_finetuning_precision,
      "default",
      name,
    );
  }
  assert.equal(int8FullFinetuningSupported(int8, INT8_HOST), true);
  // A QAT run on a host without INT8 keeps its QAT scheme.
  assert.equal(
    buildTrainingStartPayload({ ...int8, qatScheme: "int4" }, null, CUDA).qat_scheme,
    "int4",
  );
});

test("FP8 LoRA and the GGUF int8 base follow Core's verdict for this GPU", () => {
  const reason = "Unsloth: fp8_lora_tensorwise is refused on rocm: not wired.";
  const rocm = {
    ...system("rocm"),
    lora_precision_support: {
      fp8_lora: { supported: false, reason },
      gguf_int8_base: { supported: true, reason: null },
    },
  } as SystemInfoResponse;
  assert.equal(loraPrecisionRefusal(rocm, "fp8_lora"), reason);
  // A ROCm GPU Core runs it on (gfx12 once Core enables it) keeps the choice.
  assert.equal(loraPrecisionRefusal(rocm, "gguf_int8_base"), null);
  // Older backends and pending detection say nothing: the choice stays, the backend refuses at start.
  assert.equal(loraPrecisionRefusal(system("rocm"), "fp8_lora"), null);
  assert.equal(
    loraPrecisionRefusal({ ...CUDA, lora_precision_support: null } as SystemInfoResponse, "fp8_lora"),
    null,
  );
  assert.equal(loraPrecisionRefusal(null, "gguf_int8_base"), null);
});
