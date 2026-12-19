// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  ModelConfig,
  ModelProviderConfig,
  NodeConfig,
  ValidatorCodeLang,
  ValidatorConfig,
} from "../../types";
import {
  isSupportedModelProviderType,
  normalizeModelProviderType,
} from "../model-provider-types";
import { VALIDATOR_OXC_CODE_LANGS } from "../validators/code-lang";
import { isOxcCodeShape } from "../validators/oxc-code-shape";
import { isOxcValidationMode } from "../validators/oxc-mode";

export function validateSubcategoryConfigs(
  configs: Record<string, NodeConfig>,
  nameToConfig: Map<string, NodeConfig>,
  errors: string[],
): void {
  for (const config of Object.values(configs)) {
    if (config.kind !== "sampler" || config.sampler_type !== "subcategory") {
      continue;
    }
    const parentName = config.subcategory_parent;
    if (!parentName) {
      errors.push(`Subcategory ${config.name}: parent category required.`);
      continue;
    }
    const parent = nameToConfig.get(parentName);
    const parentValues =
      parent && parent.kind === "sampler" && parent.sampler_type === "category"
        ? (parent.values ?? [])
        : [];
    const mapping = config.subcategory_mapping ?? {};
    for (const value of parentValues) {
      const list = mapping[value];
      if (!list || list.length === 0) {
        errors.push(
          `Subcategory ${config.name}: '${value}' needs at least 1 subcategory.`,
        );
      }
    }
  }
}

export function validateTimedeltaConfigs(
  configs: Record<string, NodeConfig>,
  nameToConfig: Map<string, NodeConfig>,
  errors: string[],
): void {
  for (const config of Object.values(configs)) {
    if (config.kind !== "sampler" || config.sampler_type !== "timedelta") {
      continue;
    }
    const reference = config.reference_column_name?.trim() ?? "";
    if (!reference) {
      errors.push(
        `Timedelta ${config.name}: reference datetime column required.`,
      );
      continue;
    }
    const parent = nameToConfig.get(reference);
    if (
      !parent ||
      parent.kind !== "sampler" ||
      parent.sampler_type !== "datetime"
    ) {
      errors.push(
        `Timedelta ${config.name}: reference '${reference}' must be datetime.`,
      );
    }
  }
}

export function validateModelAliasLinks(
  modelAliases: Set<string>,
  modelConfigConfigs: ModelConfig[],
  errors: string[],
): void {
  for (const alias of modelAliases) {
    if (!modelConfigConfigs.some((config) => config.name === alias)) {
      errors.push(`LLM model_alias ${alias}: missing model config.`);
    }
  }
}

export function validateModelAliasKinds(
  configs: Record<string, NodeConfig>,
  modelConfigConfigs: ModelConfig[],
  errors: string[],
): void {
  const imagePresets = new Set(
    modelConfigConfigs
      .filter((config) => config.generation === "image")
      .map((config) => config.name),
  );
  for (const config of Object.values(configs)) {
    if (config.kind === "llm" && imagePresets.has(config.model_alias)) {
      errors.push(
        `LLM ${config.name}: ${config.model_alias} is an image model preset; pick a text one.`,
      );
    }
    if (
      config.kind === "image" &&
      config.model_alias &&
      modelConfigConfigs.some((preset) => preset.name === config.model_alias) &&
      !imagePresets.has(config.model_alias)
    ) {
      errors.push(
        `Image ${config.name}: ${config.model_alias} is a text model preset; pick an image one.`,
      );
    }
  }
}

export function validateModelConfigProviders(
  modelConfigConfigs: ModelConfig[],
  modelAliases: Set<string>,
  modelProviderNames: Set<string>,
  localProviderNames: Set<string>,
  errors: string[],
  defaultProvider = "",
): void {
  for (const config of modelConfigConfigs) {
    const provider = config.provider.trim();
    const alias = config.name;
    // Data Designer sends a config with no provider to the first connection.
    const isLocal = localProviderNames.has(provider || defaultProvider);
    const isUsed = modelAliases.has(alias);
    const model = config.model.trim();
    const isLegacyLocalPlaceholder = model.toLowerCase() === "local";

    if (!isLocal && isUsed && isLegacyLocalPlaceholder) {
      errors.push(`Model config ${alias}: model is required.`);
      continue;
    }
    if (isLocal && isUsed && !model && config.generation !== "image") {
      errors.push(`Model config ${alias}: choose a local model.`);
    }
    if (!isLocal && isUsed && !model) {
      errors.push(`Model config ${alias}: model is required.`);
    }
    if (provider && !modelProviderNames.has(provider)) {
      errors.push(`Model config ${alias}: provider ${provider} not found.`);
    }
  }
}

export function validateUsedProviders(
  modelProviderConfigs: ModelProviderConfig[],
  modelConfigConfigs: ModelConfig[],
  errors: string[],
  modelAliases: Set<string> = new Set(),
): void {
  const defaultProvider = modelProviderConfigs[0]?.name ?? "";
  // Data Designer sends a preset with no provider to the first connection, but only a used one goes out.
  const usedProviders = new Set(
    modelConfigConfigs
      .map(
        (config) =>
          config.provider.trim() ||
          (modelAliases.has(config.name) ? defaultProvider : ""),
      )
      .filter(Boolean),
  );
  for (const provider of modelProviderConfigs) {
    if (!usedProviders.has(provider.name)) {
      continue;
    }
    if (provider.is_local) {
      continue;
    }
    if (!provider.endpoint.trim()) {
      errors.push(`Model provider ${provider.name}: endpoint is required.`);
    }
    const providerType =
      normalizeModelProviderType(provider.provider_type) || "openai";
    if (!isSupportedModelProviderType(providerType)) {
      errors.push(
        `Model provider ${provider.name}: provider_type '${providerType}' is not supported by Data Designer. Use openai for OpenAI-compatible providers or anthropic for native Anthropic.`,
      );
    }
  }
}

export function validateValidatorConfigs(
  configs: Record<string, NodeConfig>,
  nameToConfig: Map<string, NodeConfig>,
  errors: string[],
): void {
  for (const config of Object.values(configs)) {
    if (config.kind !== "validator") {
      continue;
    }
    const target = (config as ValidatorConfig).target_columns[0]?.trim();
    if (!target) {
      continue;
    }
    const targetConfig = nameToConfig.get(target);
    if (!targetConfig) {
      errors.push(`Validator ${config.name}: target '${target}' not found.`);
      continue;
    }
    if (
      config.validator_type === "json" ||
      config.validator_type === "markdown"
    ) {
      if (
        targetConfig.kind !== "llm" &&
        targetConfig.kind !== "expression" &&
        targetConfig.kind !== "sampler"
      ) {
        errors.push(
          `Validator ${config.name}: target '${target}' must be a generated field.`,
        );
      }
      continue;
    }
    if (targetConfig.kind !== "llm" || targetConfig.llm_type !== "code") {
      errors.push(
        `Validator ${config.name}: target '${target}' must be LLM Code.`,
      );
      continue;
    }
    if (
      config.validator_type === "oxc" &&
      !VALIDATOR_OXC_CODE_LANGS.includes(
        (targetConfig.code_lang ?? "").trim() as ValidatorCodeLang,
      )
    ) {
      errors.push(
        `Validator ${config.name}: target '${target}' must use javascript/typescript/jsx/tsx.`,
      );
      continue;
    }
    if (
      config.validator_type === "oxc" &&
      !isOxcValidationMode(config.oxc_validation_mode)
    ) {
      errors.push(
        `Validator ${config.name}: oxc_validation_mode '${config.oxc_validation_mode}' is invalid.`,
      );
      continue;
    }
    if (
      config.validator_type === "oxc" &&
      !isOxcCodeShape(config.oxc_code_shape)
    ) {
      errors.push(
        `Validator ${config.name}: oxc_code_shape '${config.oxc_code_shape}' is invalid.`,
      );
      continue;
    }
    if (
      config.validator_type !== "oxc" &&
      (targetConfig.code_lang ?? "").trim() !== config.code_lang.trim()
    ) {
      errors.push(
        `Validator ${config.name}: code_lang '${config.code_lang}' must match target '${target}' (${targetConfig.code_lang ?? "unknown"}).`,
      );
    }
  }
}
