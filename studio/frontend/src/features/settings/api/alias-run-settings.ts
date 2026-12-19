// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type PerModelConfig,
  savedContextPin,
} from "../../model-picker/model-config/per-model-config.ts";
import type { AliasLoadSettings } from "./model-aliases.ts";

/** Saved run settings are keyed by repo across quants, so `repo:QUANT` reads its repo's sets. */
export function aliasRunSettingsModelId(model: string): string {
  const trimmed = model.trim();
  const colon = trimmed.lastIndexOf(":");
  const base = colon > 0 ? trimmed.slice(0, colon) : trimmed;
  return colon > 0 && base.includes("/") && !trimmed.slice(colon + 1).includes("/")
    ? base
    : trimmed;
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
