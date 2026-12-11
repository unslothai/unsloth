// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { hfCacheRepoId } from "../../hub/lib/model-identity.ts";

export interface GgufRunBase {
  repo?: string | null;
  filename?: string | null;
  quant?: string | null;
}

export function exportBaseModelLabel(
  baseModel: string | null | undefined,
  ggufBase: GgufRunBase | null | undefined,
): string {
  if (ggufBase?.repo) {
    const quant = ggufBase.quant ?? ggufBase.filename;
    return quant ? `${ggufBase.repo} (${quant})` : ggufBase.repo;
  }
  if (ggufBase?.filename) return ggufBase.filename;
  if (!baseModel) return "—";
  return hfCacheRepoId(baseModel) ?? baseModel;
}

/** A GGUF run defaults to its LoRA: merging into the quantized base and re-quantizing can round the LoRA away. */
export function defaultGgufTarget(
  current: "model" | "lora",
  ggufRun: boolean,
  previousWasGgufRun: boolean,
): "model" | "lora" {
  if (ggufRun) return "lora";
  return previousWasGgufRun ? "model" : current;
}
