// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ModelType = "vision" | "audio" | "embeddings" | "text" | "decision";
export type TrainingMethod = "qlora" | "lora" | "full" | "cpt";

export function isTrainingMethod(value: unknown): value is TrainingMethod {
  return (
    value === "qlora" || value === "lora" || value === "full" || value === "cpt"
  );
}

export function isAdapterMethod(method: TrainingMethod): boolean {
  return method === "lora" || method === "qlora" || method === "cpt";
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
/** Unsloth's low-bit LoRA base, quantized while a 16-bit checkpoint loads; "default" keeps QLoRA / LoRA. */
export type LoraBasePrecision =
  | "default"
  | "fp8"
  | "fp8_block"
  | "fp8_lora"
  | "nvfp4"
  | "mxfp4";
export const LORA_BASE_PRECISIONS: readonly LoraBasePrecision[] = [
  "default",
  "fp8_lora",
  "fp8",
  "fp8_block",
  "nvfp4",
  "mxfp4",
];
/** Unsloth's quantization-aware training schemes; "none" is off (sent as null). */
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
