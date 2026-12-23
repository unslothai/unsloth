// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DEFAULT_PREFERENCE_CONFIG,
  PREFERENCE_METHODS,
  type DpoLossType,
  type KtoLossType,
  type PreferenceConfig,
  type PreferenceLossType,
  type PreferenceMethod,
} from "@/config/training";
import type { TranslationKey } from "@/i18n";
import type { PreferenceTrainingRequest } from "../types/api";

export const DPO_LOSS_TYPES: readonly DpoLossType[] = ["sigmoid", "ipo", "hinge"];
export const KTO_LOSS_TYPES: readonly KtoLossType[] = ["kto", "apo_zero_unpaired"];

/** The training_type the API takes for each method (a LoRA/QLoRA run with that rl_method). */
export const PREFERENCE_TRAINING_TYPE: Record<PreferenceMethod, string> = {
  dpo: "DPO",
  orpo: "ORPO",
  kto: "KTO",
};

export function preferenceLossTypes(
  method: PreferenceMethod,
): readonly PreferenceLossType[] {
  if (method === "dpo") {
    return DPO_LOSS_TYPES;
  }
  if (method === "kto") {
    return KTO_LOSS_TYPES;
  }
  return [];
}

function blankToNull(value: string): string | null {
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

/** The preference section of /api/train/start; fields the method does not read are left out. */
export function preferenceRequestFrom(
  config: PreferenceConfig,
): PreferenceTrainingRequest {
  const isKto = config.method === "kto";
  const lossType =
    config.lossType && preferenceLossTypes(config.method).includes(config.lossType)
      ? config.lossType
      : null;
  return {
    prompt_column: blankToNull(config.promptColumn),
    chosen_column: blankToNull(config.chosenColumn),
    rejected_column: blankToNull(config.rejectedColumn),
    ...(isKto
      ? {
          completion_column: blankToNull(config.completionColumn),
          label_column: blankToNull(config.labelColumn),
          desirable_weight: config.desirableWeight,
          undesirable_weight: config.undesirableWeight,
        }
      : {}),
    system_prompt: blankToNull(config.systemPrompt),
    beta: config.beta,
    loss_type: lossType,
    ...(config.maxPromptLength != null
      ? { max_prompt_length: config.maxPromptLength }
      : {}),
  };
}

function finite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function text(value: unknown): string {
  return typeof value === "string" ? value : "";
}

export function preferenceMethodFrom(value: unknown): PreferenceMethod | null {
  return PREFERENCE_METHODS.find((method) => method === value) ?? null;
}

/** The inverse of preferenceRequestFrom, for a saved run or an imported YAML; unknown fields keep defaults. */
export function preferenceConfigFrom(
  value: unknown,
  method: unknown,
): PreferenceConfig {
  const resolved = preferenceMethodFrom(method) ?? DEFAULT_PREFERENCE_CONFIG.method;
  if (typeof value !== "object" || value === null) {
    return { ...DEFAULT_PREFERENCE_CONFIG, method: resolved };
  }
  const v = value as Record<string, unknown>;
  const lossType =
    preferenceLossTypes(resolved).find((t) => t === v.loss_type) ?? null;
  const maxPromptLength = finite(v.max_prompt_length);
  return {
    ...(maxPromptLength != null ? { maxPromptLength } : {}),
    method: resolved,
    promptColumn: text(v.prompt_column),
    chosenColumn: text(v.chosen_column),
    rejectedColumn: text(v.rejected_column),
    completionColumn: text(v.completion_column),
    labelColumn: text(v.label_column),
    systemPrompt: text(v.system_prompt),
    beta: finite(v.beta),
    lossType,
    desirableWeight: finite(v.desirable_weight),
    undesirableWeight: finite(v.undesirable_weight),
  };
}

/** The first preference setting the backend would refuse, as a validation message key. */
export function preferenceValidationError(
  config: PreferenceConfig,
  batchSize: number,
  contextLength: number,
): TranslationKey | null {
  if (config.beta != null && !(config.beta > 0 && config.beta <= 10)) {
    return "studio.training.validation.preferenceBeta";
  }
  if (
    config.method === "kto" &&
    batchSize < 2 &&
    (config.lossType == null || config.lossType === "kto")
  ) {
    return "studio.training.validation.preferenceKtoBatchSize";
  }
  if (
    config.maxPromptLength != null &&
    config.maxPromptLength >= contextLength
  ) {
    return "studio.training.validation.preferencePromptLength";
  }
  return null;
}
