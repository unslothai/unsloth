// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { normalizeTypedNumber } from "@/lib/typed-number";
import type { ModelConfig, ModelProviderConfig } from "../../types";
import { parseJsonObject } from "./parse";

export function buildModelProvider(
  config: ModelProviderConfig,
  errors: string[],
): Record<string, unknown> {
  if (config.is_local === true) {
    return {
      name: config.name,
      endpoint: "",
      provider_type: "openai",
      extra_headers: {},
      extra_body: {},
      is_local: true,
    };
  }

  const providerType = config.provider_type.trim().toLowerCase() || "openai";
  const extraHeaders = parseJsonObject(
    config.extra_headers,
    `Provider ${config.name} extra_headers`,
    errors,
  );
  const extraBody = parseJsonObject(
    config.extra_body,
    `Provider ${config.name} extra_body`,
    errors,
  );
  return {
    name: config.name,
    endpoint: config.endpoint,
    provider_type: providerType,
    api_key_env: config.api_key_env?.trim() || undefined,
    api_key: config.api_key?.trim() || undefined,
    extra_headers: extraHeaders ?? {},
    extra_body: extraBody ?? {},
  };
}

function assignFiniteNumber(
  target: Record<string, unknown>,
  key: string,
  rawValue: string | undefined,
  whole = false,
): void {
  const trimmed = rawValue?.trim();
  if (!trimmed) {
    return;
  }

  const parsed = Number(normalizeTypedNumber(trimmed, whole));
  if (Number.isFinite(parsed)) {
    target[key] = whole ? Math.trunc(parsed) : parsed;
  }
}

const LOCAL_SIZE = /^\d{1,5}\s*x\s*\d{1,5}$/;
const REMOTE_SIZE = /^(?:auto|\d+x\d+)$/i;

function imageNumber(value: unknown): unknown {
  return typeof value === "string" && value.trim() ? Number(value) : value;
}

function validateLocalImageOptions(
  name: string,
  options: Record<string, unknown>,
  errors: string[],
): void {
  const raw = options.size ?? "";
  const size = typeof raw === "string" ? raw.trim().toLowerCase() : raw;
  if (size !== "" && size !== "auto") {
    if (typeof size !== "string" || !LOCAL_SIZE.test(size)) {
      errors.push(`Model ${name}: image size must look like 1024x1024.`);
    } else if (
      size
        .split("x")
        .map(Number)
        .some((side) => side < 256 || side > 2048 || side % 16 !== 0)
    ) {
      errors.push(
        `Model ${name}: image size must be 256 to 2048 on each side, in steps of 16.`,
      );
    }
  }

  const steps = imageNumber(options.steps);
  if (
    steps != null &&
    !(
      typeof steps === "number" &&
      Number.isInteger(steps) &&
      steps >= 1 &&
      steps <= 100
    )
  ) {
    errors.push(
      `Model ${name}: image steps must be a whole number from 1 to 100.`,
    );
  }
  const guidance = imageNumber(options.guidance);
  if (
    guidance != null &&
    !(typeof guidance === "number" && guidance >= 0 && guidance <= 20)
  ) {
    errors.push(`Model ${name}: image guidance must be 0 to 20.`);
  }
}

function buildImageInferenceParameters(
  config: ModelConfig,
  errors: string[],
  local: boolean,
  used: boolean,
): Record<string, unknown> {
  const inference: Record<string, unknown> = { generation_type: "image" };
  assignFiniteNumber(inference, "timeout", config.inference_timeout, true);
  const imageOptions: Record<string, unknown> = {};
  const size = config.image_size?.trim();
  if (size) {
    if (!(local || REMOTE_SIZE.test(size))) {
      errors.push(`Model ${config.name}: image size must look like 1024x1024.`);
    }
    imageOptions.size = size;
  }
  if (local) {
    for (const [key, raw] of [
      ["steps", config.image_steps],
      ["guidance", config.image_guidance],
    ] as const) {
      if (raw?.trim()) {
        imageOptions[key] = Number(normalizeTypedNumber(raw));
      }
    }
  } else {
    assignFiniteNumber(imageOptions, "steps", config.image_steps, true);
    assignFiniteNumber(imageOptions, "guidance", config.image_guidance);
  }
  const extraBody = parseJsonObject(
    config.inference_extra_body,
    `Model ${config.name} inference extra_body`,
    errors,
  );
  const merged = { ...imageOptions, ...(extraBody ?? {}) };
  if (local && used) {
    validateLocalImageOptions(config.name, merged, errors);
  }
  if (Object.keys(merged).length > 0) {
    inference.extra_body = merged;
  }
  return inference;
}

function buildInferenceParameters(
  config: ModelConfig,
  errors: string[],
): Record<string, unknown> {
  const inference: Record<string, unknown> = {};
  assignFiniteNumber(inference, "temperature", config.inference_temperature);
  assignFiniteNumber(inference, "top_p", config.inference_top_p);
  assignFiniteNumber(inference, "max_tokens", config.inference_max_tokens, true);
  assignFiniteNumber(
    inference,
    "timeout",
    config.inference_timeout,
    true,
  );

  const extraBody = parseJsonObject(
    config.inference_extra_body,
    `Model ${config.name} inference extra_body`,
    errors,
  );
  if (extraBody) {
    inference.extra_body = extraBody;
  }

  return inference;
}

export function buildModelConfig(
  config: ModelConfig,
  errors: string[],
  { local, used } = { local: false, used: true },
): Record<string, unknown> {
  const image = config.generation === "image";
  const inference = image
    ? buildImageInferenceParameters(config, errors, local, used)
    : buildInferenceParameters(config, errors);
  const ggufVariant = image && local ? undefined : config.gguf_variant?.trim();
  const model =
    image && (local || !config.model.trim()) ? "local" : config.model;

  return {
    alias: config.name,
    model,
    gguf_variant: ggufVariant || undefined,
    provider: config.provider || undefined,
    inference_parameters:
      Object.keys(inference).length > 0 ? inference : undefined,
    skip_health_check: config.skip_health_check || undefined,
  };
}
