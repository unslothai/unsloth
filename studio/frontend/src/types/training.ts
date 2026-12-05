// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ModelType = "vision" | "audio" | "embeddings" | "text" | "decision";
export type TrainingMethod = "qlora" | "lora" | "dpo" | "full" | "cpt";

export function isTrainingMethod(value: unknown): value is TrainingMethod {
  return (
    value === "qlora" ||
    value === "lora" ||
    value === "dpo" ||
    value === "full" ||
    value === "cpt"
  );
}

export function isAdapterMethod(method: TrainingMethod): boolean {
  return (
    method === "lora" || method === "qlora" || method === "dpo" || method === "cpt"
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
export type DatasetFormat =
  | "auto"
  | "alpaca"
  | "chatml"
  | "sharegpt"
  | "preference"
  | "raw";
export type GradientCheckpointing = "none" | "true" | "unsloth" | "mlx";
