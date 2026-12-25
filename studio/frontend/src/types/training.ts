// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ModelType = "vision" | "audio" | "embeddings" | "text" | "decision";
export type TrainingMethod =
  | "qlora"
  | "lora"
  | "full"
  | "cpt"
  | "grpo"
  | "preference";

export function isTrainingMethod(value: unknown): value is TrainingMethod {
  return (
    value === "qlora" ||
    value === "lora" ||
    value === "full" ||
    value === "cpt" ||
    value === "grpo" ||
    value === "preference"
  );
}

export type TrainingObjective = "sft" | "dpo" | "orpo" | "grpo";

export const TRAINING_OBJECTIVES: readonly TrainingObjective[] = [
  "sft",
  "dpo",
  "orpo",
  "grpo",
];

export function isTrainingObjective(
  value: unknown,
): value is TrainingObjective {
  return TRAINING_OBJECTIVES.includes(value as TrainingObjective);
}

/** "required" refuses Python rewards without an OS sandbox; "auto" falls back to software safeguards. */
export type GrpoPythonRewardIsolation = "required" | "auto";
export type GrpoVariant = "dapo" | "dr_grpo" | "bnpo" | "grpo" | "gspo";

export const GRPO_VARIANTS: readonly GrpoVariant[] = [
  "dapo",
  "dr_grpo",
  "gspo",
  "bnpo",
  "grpo",
];

export interface GrpoRewardSelection {
  name: string;
  weight: number;
}

export function isAdapterMethod(method: TrainingMethod): boolean {
  return (
    method === "lora" ||
    method === "qlora" ||
    method === "cpt" ||
    method === "grpo" ||
    method === "preference"
  );
}
export type DatasetSource = "huggingface" | "upload" | "s3";

export interface S3Config {
  bucket: string;
  region: string;
  prefix?: string;
  accessKeyId?: string;
  secretAccessKey?: string;
  useIamRole?: boolean;
}
export type DatasetFormat = "auto" | "alpaca" | "chatml" | "sharegpt" | "raw";
export type GradientCheckpointing = "none" | "true" | "unsloth" | "mlx";
export type GgufInt8Base = "auto" | "on" | "off";
export type LoraBasePrecision =
  | "default"
  | "fp8"
  | "fp8_block"
  | "fp8_block_experts"
  | "fp8_lora"
  | "nvfp4"
  | "mxfp4";
export const LORA_BASE_PRECISIONS: readonly LoraBasePrecision[] = [
  "default",
  "fp8_lora",
  "fp8",
  "fp8_block",
  "fp8_block_experts",
  "nvfp4",
  "mxfp4",
];
export type FullFinetuningPrecision = "default" | "int8";
export const FULL_FINETUNING_PRECISIONS: readonly FullFinetuningPrecision[] = [
  "default",
  "int8",
];
export type QatScheme =
  | "none"
  | "int4"
  | "int8"
  | "int8-int4"
  | "fp8-int4"
  | "fp8-fp8"
  | "nvfp4"
  | "mxfp8"
  | "cactus";
export const QAT_SCHEMES: readonly QatScheme[] = [
  "none",
  "int4",
  "int8",
  "int8-int4",
  "fp8-int4",
  "fp8-fp8",
  "nvfp4",
  "mxfp8",
  "cactus",
];
