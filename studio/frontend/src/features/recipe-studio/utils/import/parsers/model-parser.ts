// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ModelConfig, ModelProviderConfig } from "../../../types";
import { isRecord, readNumberString, readString } from "../helpers";

export function parseModelProvider(
  provider: Record<string, unknown>,
  name: string,
  id: string,
): ModelProviderConfig {
  return {
    id,
    kind: "model_provider",
    name,
    endpoint: readString(provider.endpoint) ?? "",
    provider_type: readString(provider.provider_type) ?? "openai",
    api_key_env: readString(provider.api_key_env) ?? "",
    api_key: readString(provider.api_key) ?? "",
    extra_headers: isRecord(provider.extra_headers)
      ? JSON.stringify(provider.extra_headers, null, 2)
      : "",
    extra_body: isRecord(provider.extra_body)
      ? JSON.stringify(provider.extra_body, null, 2)
      : "",
    is_local: provider.is_local === true,
  };
}

function parseImageModelConfig(
  model: Record<string, unknown>,
  inference: Record<string, unknown>,
  name: string,
  id: string,
): ModelConfig {
  const { size, steps, guidance, ...extraBody } = isRecord(inference.extra_body)
    ? (inference.extra_body as Record<string, unknown>)
    : {};
  const modelName = readString(model.model) ?? "";
  return {
    id,
    kind: "model_config",
    name,
    model: modelName.toLowerCase() === "local" ? "" : modelName,
    provider: readString(model.provider) ?? "",
    generation: "image",
    image_size: readString(size) ?? "",
    image_steps: readNumberString(steps),
    image_guidance: readNumberString(guidance),
    inference_timeout: readNumberString(inference.timeout),
    inference_extra_body:
      Object.keys(extraBody).length > 0
        ? JSON.stringify(extraBody, null, 2)
        : "",
    skip_health_check: model.skip_health_check === true,
  };
}

export function parseModelConfig(
  model: Record<string, unknown>,
  name: string,
  id: string,
): ModelConfig {
  const inference = isRecord(model.inference_parameters)
    ? (model.inference_parameters as Record<string, unknown>)
    : {};
  if (inference.generation_type === "image") {
    return parseImageModelConfig(model, inference, name, id);
  }
  return {
    id,
    kind: "model_config",
    name,
    model: readString(model.model) ?? "",
    gguf_variant: readString(model.gguf_variant) ?? undefined,
    provider: readString(model.provider) ?? "",
    inference_temperature: readNumberString(inference.temperature),
    inference_top_p: readNumberString(inference.top_p),
    inference_max_tokens: readNumberString(inference.max_tokens),
    inference_timeout: readNumberString(inference.timeout),
    inference_extra_body: isRecord(inference.extra_body)
      ? JSON.stringify(inference.extra_body, null, 2)
      : "",
    skip_health_check:
      typeof model.skip_health_check === "boolean"
        ? model.skip_health_check
        : false,
  };
}
