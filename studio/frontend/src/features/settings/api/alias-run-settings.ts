// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type PerModelConfig,
  savedContextPin,
} from "../../model-picker/model-config/per-model-config.ts";
import { splitQuantSuffix } from "../../model-picker/model-config/model-identity.ts";
import { SPECULATIVE_TYPES } from "../../../lib/speculative-modes.ts";
import type { AliasLoadSettings } from "./model-aliases.ts";

// Only a real quant suffix is dropped: Ollama tags and path colons are part of the identity.
export function aliasRunSettingsModelId(model: string): string {
  const trimmed = model.trim();
  return splitQuantSuffix(trimmed)?.[0] ?? trimmed;
}

export function aliasLoadSettingsFromRunSettings(
  config: Pick<PerModelConfig, "customContextLength" | "maxSeqLength" | "kvCacheDtype" | "speculativeType">,
): AliasLoadSettings {
  return {
    max_seq_length: savedContextPin(config) ?? undefined,
    kv_cache_dtype: config.kvCacheDtype ?? undefined,
    // MLX-only modes (eagle3) would fail the alias save.
    speculative_type:
      config.speculativeType &&
      (SPECULATIVE_TYPES as readonly string[]).includes(config.speculativeType)
        ? config.speculativeType
        : undefined,
  };
}
