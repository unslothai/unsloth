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
/** LoRA on a GGUF file: the frozen base GEMMs on int8 (auto = Unsloth decides by GPU and free VRAM). */
export type GgufInt8Base = "auto" | "on" | "off";
