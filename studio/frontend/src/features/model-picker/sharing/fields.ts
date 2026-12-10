// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatExtraArgs } from "../model-config/llama-extra-args";
import {
  type PerModelConfig,
  CACHE_RAM_MAX,
  CACHE_RAM_MIN,
  CONTEXT_LENGTH_MIN,
  CTX_CHECKPOINTS_MAX,
  CTX_CHECKPOINTS_MIN,
  KV_CACHE_DTYPES,
  LOAD_MODES,
  MLX_KV_QUANTS,
  N_BATCH_MAX,
  N_BATCH_MIN,
  N_PARALLEL_MAX,
  N_PARALLEL_MIN,
  SPECULATIVE_TYPES,
  savedContextPin,
} from "../model-config/per-model-config";
import { MLX_ONLY_SPEC_TYPES } from "@/lib/speculative-modes";
import { validSharedExtraArgs } from "./extra-args";

type Validator = (value: unknown) => boolean;

const integer = (value: unknown, min: number, max: number): boolean =>
  typeof value === "number" &&
  Number.isSafeInteger(value) &&
  value >= min &&
  value <= max;
const nullable =
  (valid: Validator): Validator =>
  (value) =>
    value === null || valid(value);
const choice = (value: unknown, values: readonly unknown[]): boolean =>
  values.includes(value);
const boolean: Validator = (value) => typeof value === "boolean";

const gpuId: Validator = (value) => integer(value, 0, 255);
const mlxOffload = nullable(
  (value) =>
    value === "off" ||
    (typeof value === "number" &&
      Number.isFinite(value) &&
      value > 0 &&
      value <= 1),
);
// Mirrors LoadRequest.engram_precision.
const ENGRAM_PRECISION = /^[A-Za-z0-9_]{1,32}$/;
const cacheType = nullable(
  (value) => value === "f16" || choice(value, KV_CACHE_DTYPES),
);

// Engine choices stay local: the recipient may not have vLLM or SGLang installed.
export type SharedConfigKey = Exclude<
  keyof PerModelConfig,
  | "chatTemplateOverride"
  | "tensorSplit"
  | "maxSeqLength"
  // Each asks for consent or depends on the machine; Preserve dtype is for local checkpoints.
  | "mlxInt8Prefill"
  | "mlxAnePrefill"
  | "mlxFastVerify"
  | "mlxPreserveDtype"
  | "npuPowerMode"
  | "npuPrefillChunkLen"
  | "npuImgPreResize"
  | "engine"
  | "enginePrecision"
  | "engineParallelism"
  | "engineKvCacheDtype"
  | "engineSeed"
  | "engineGpuMemoryUtilization"
  | "loadIn4bit"
  // A named drafter can be a local directory.
  | "specDraftModel"
>;
type Field = { label: string; valid: Validator; error?: string };

export const SHARED_CONFIG_FIELDS: Record<SharedConfigKey, Field> = {
  customContextLength: {
    label: "Context",
    valid: nullable((value) =>
      integer(value, CONTEXT_LENGTH_MIN, 2_147_483_647),
    ),
  },
  kvCacheDtype: { label: "KV cache type", valid: cacheType },
  speculativeType: {
    label: "Speculative decoding",
    valid: nullable((value) =>
      choice(value, [...SPECULATIVE_TYPES, ...MLX_ONLY_SPEC_TYPES]),
    ),
  },
  specDraftNMax: {
    label: "Draft tokens",
    valid: nullable((value) => integer(value, 1, 16)),
  },
  specDraftCacheDtype: { label: "Draft KV cache type", valid: cacheType },
  nParallel: {
    label: "Parallel slots",
    valid: nullable((value) => integer(value, N_PARALLEL_MIN, N_PARALLEL_MAX)),
  },
  reasoningBudget: {
    label: "Reasoning budget",
    valid: (value) => integer(value, -1, 2_147_483_647),
  },
  reasoningBudgetMessage: {
    label: "Reasoning budget message",
    valid: (value) => value === "",
    error:
      "Custom reasoning messages cannot be shared through links. Configure them locally instead.",
  },
  nBatch: {
    label: "Batch size",
    valid: nullable((value) => integer(value, N_BATCH_MIN, N_BATCH_MAX)),
  },
  nUbatch: {
    label: "Micro-batch size",
    valid: nullable((value) => integer(value, N_BATCH_MIN, N_BATCH_MAX)),
  },
  loadMode: {
    label: "Load mode",
    valid: nullable((value) => choice(value, LOAD_MODES)),
  },
  ctxCheckpoints: {
    label: "Context checkpoints",
    valid: nullable((value) =>
      integer(value, CTX_CHECKPOINTS_MIN, CTX_CHECKPOINTS_MAX),
    ),
  },
  cacheRam: {
    label: "Prompt cache RAM",
    valid: nullable((value) => integer(value, CACHE_RAM_MIN, CACHE_RAM_MAX)),
  },
  tensorParallel: { label: "Tensor parallel", valid: boolean },
  disableVision: { label: "Disable vision", valid: boolean },
  engramPrecision: {
    label: "Engram table",
    // A link spells null as "null", which must not read as a precision of that name.
    valid: nullable(
      (value) =>
        typeof value === "string" &&
        value !== "null" &&
        ENGRAM_PRECISION.test(value),
    ),
  },
  llamaExtraArgs: {
    label: "Extra arguments",
    valid: nullable(validSharedExtraArgs),
    error:
      "Shared extra arguments require supported inference options and valid values. File, network, tool and template options cannot be shared.",
  },
  gpuMemoryMode: {
    label: "GPU memory mode",
    valid: (value) => value === "auto" || value === "manual",
  },
  gpuLayers: {
    label: "GPU layers",
    valid: (value) => integer(value, -1, 2_147_483_647),
  },
  nCpuMoe: {
    label: "CPU MoE layers",
    valid: (value) => integer(value, 0, 2_147_483_647),
  },
  selectedGpuIds: {
    label: "GPU devices",
    valid: nullable(
      (value) =>
        Array.isArray(value) &&
        value.length > 0 &&
        value.length <= 256 &&
        value.every(gpuId) &&
        new Set(value).size === value.length,
    ),
  },
  selectedGpuIndexKind: {
    label: "GPU device index type",
    valid: nullable(
      (value) =>
        value === "physical" || value === "vulkan" || value === "cuda_device",
    ),
  },
  mlxKvQuant: {
    label: "KV cache quantization",
    valid: nullable((value) => choice(value, MLX_KV_QUANTS)),
  },
  mlxPleOffload: { label: "PLE on disk", valid: mlxOffload },
  mlxExpertOffload: { label: "Experts on disk", valid: mlxOffload },
};

export const SHARED_CONFIG_KEYS = Object.keys(
  SHARED_CONFIG_FIELDS,
) as SharedConfigKey[];

export type SharedRunFormat = "gguf" | "mlx";

// What each runtime's load reads; a link for one never carries the other's settings.
const MLX_ONLY_KEYS: readonly SharedConfigKey[] = [
  "mlxKvQuant",
  "mlxPleOffload",
  "mlxExpertOffload",
];
const FORMAT_KEYS: Record<SharedRunFormat, readonly SharedConfigKey[]> = {
  gguf: SHARED_CONFIG_KEYS.filter((key) => !MLX_ONLY_KEYS.includes(key)),
  mlx: [
    "customContextLength",
    "speculativeType",
    "specDraftNMax",
    "nParallel",
    "reasoningBudget",
    "reasoningBudgetMessage",
    "nBatch",
    "nUbatch",
    "cacheRam",
    "disableVision",
    ...MLX_ONLY_KEYS,
  ],
};

export function sharedConfigKeys(
  format: SharedRunFormat,
): readonly SharedConfigKey[] {
  return FORMAT_KEYS[format];
}

/** Whether `value` is shareable for `key` in a link of `format`; GGUF run settings never offer MLX-only speculative modes. */
export function validSharedField(
  format: SharedRunFormat,
  key: SharedConfigKey,
  value: unknown,
): boolean {
  return (
    SHARED_CONFIG_FIELDS[key].valid(value) &&
    !(
      format === "gguf" &&
      key === "speculativeType" &&
      choice(value, MLX_ONLY_SPEC_TYPES)
    )
  );
}

export function isSharedConfigKey(key: string): key is SharedConfigKey {
  return Object.hasOwn(SHARED_CONFIG_FIELDS, key);
}

export function formatSharedConfigValue(
  key: SharedConfigKey,
  config: Partial<PerModelConfig>,
): string {
  if (key === "llamaExtraArgs") {
    return formatExtraArgs(config.llamaExtraArgs) || "No extra arguments";
  }
  const value = config[key];
  return value == null
    ? "Default"
    : typeof value === "string" && value !== ""
      ? value
      : JSON.stringify(value);
}

/** The settings an import is compared against: an MLX link carrying a context clears the legacy pin it replaces. */
export function sharedRunConfigBaseline(
  config: PerModelConfig,
  patch: Partial<PerModelConfig>,
  format?: "mlx",
): PerModelConfig {
  return format === "mlx" && Object.hasOwn(patch, "customContextLength")
    ? { ...config, customContextLength: savedContextPin(config) }
    : config;
}

export function mergeSharedRunConfig(
  defaults: PerModelConfig,
  patch: Partial<PerModelConfig>,
  format?: "mlx",
): PerModelConfig {
  const provided = Object.fromEntries(
    SHARED_CONFIG_KEYS.filter((key) => Object.hasOwn(patch, key))
      .map((key) => [key, patch[key]] as const)
      .filter(([, value]) => value !== undefined)
      .map(([key, value]) => [key, Array.isArray(value) ? [...value] : value]),
  );
  const gpuSelectionChanged = (
    ["selectedGpuIds", "selectedGpuIndexKind"] as const
  ).some(
    (key) =>
      Object.hasOwn(provided, key) &&
      JSON.stringify(provided[key] ?? null) !==
        JSON.stringify(defaults[key] ?? null),
  );
  if (
    gpuSelectionChanged ||
    provided.gpuMemoryMode === "auto" ||
    provided.gpuLayers === -1
  ) {
    provided.tensorSplit = null;
  }
  // An MLX pin lives in customContextLength alone; older records kept it in maxSeqLength.
  if (format === "mlx" && Object.hasOwn(provided, "customContextLength")) {
    provided.maxSeqLength = null;
  }
  return { ...defaults, ...provided };
}
