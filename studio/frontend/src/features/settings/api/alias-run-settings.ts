// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type PerModelConfig,
  savedContextPin,
} from "../../model-picker/model-config/per-model-config.ts";
import { splitQuantSuffix } from "../../model-picker/model-config/model-identity.ts";
import type { AliasLoadSettings } from "./model-aliases.ts";

/** Saved run settings are keyed by model across quants, so `repo:QUANT` reads its repo's sets. Only a
 * real quant suffix is dropped: Ollama tags and colons in local paths are part of the identity. */
export function aliasRunSettingsModelId(model: string): string {
  const trimmed = model.trim();
  return splitQuantSuffix(trimmed)?.[0] ?? trimmed;
}

/** The three fields an alias carries; a saved set's other fields (sampling, GPU memory) do not apply. */
export function aliasLoadSettingsFromRunSettings(
  config: Pick<PerModelConfig, "customContextLength" | "maxSeqLength" | "kvCacheDtype" | "speculativeType">,
): AliasLoadSettings {
  return {
    max_seq_length: savedContextPin(config) ?? undefined,
    kv_cache_dtype: config.kvCacheDtype ?? undefined,
    speculative_type: config.speculativeType ?? undefined,
  };
}
