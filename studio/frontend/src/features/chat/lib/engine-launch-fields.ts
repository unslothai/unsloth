// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LoadModelRequest } from "../types/api";
import type { InferenceParams } from "../types/runtime";
import { isManagedEngineId, isStackEngine } from "../../../lib/managed-engine.ts";

export type EngineLaunchFields = Required<
  Pick<
    LoadModelRequest,
    | "engine_kv_cache_dtype"
    | "engine_seed"
    | "engine_gpu_memory_utilization"
    | "engine_mtp"
    | "engine_parallel_requests"
    | "engine_vram_reserve_mib"
    | "engine_yarn_factor"
  >
>;

const STACK_LAUNCH_DEFAULTS = {
  engine_kv_cache_dtype: "auto",
  engine_seed: null,
  engine_gpu_memory_utilization: null,
} as const;

const STRATA_LAUNCH_DEFAULTS = {
  engine_mtp: "auto",
  engine_parallel_requests: null,
  engine_vram_reserve_mib: null,
  engine_yarn_factor: null,
} as const;

export const DEFAULT_ENGINE_LAUNCH_FIELDS: EngineLaunchFields = {
  ...STACK_LAUNCH_DEFAULTS,
  ...STRATA_LAUNCH_DEFAULTS,
};

export function nonStackEngineFields(engine: unknown) {
  const strata = engine === "strata" ? {} : STRATA_LAUNCH_DEFAULTS;
  return isManagedEngineId(engine) && !isStackEngine(engine)
    ? {
        engine_precision: "auto" as const,
        engine_parallelism: "tensor" as const,
        ...STACK_LAUNCH_DEFAULTS,
        ...strata,
      }
    : strata;
}

export function engineLaunchFieldsFromParams(
  params: Pick<
    InferenceParams,
    | "engineKvCacheDtype"
    | "engineSeed"
    | "engineGpuMemoryUtilization"
    | "engineMtp"
    | "engineParallelRequests"
    | "engineVramReserveMib"
    | "engineYarnFactor"
  >,
): EngineLaunchFields {
  return {
    engine_kv_cache_dtype: params.engineKvCacheDtype ?? "auto",
    engine_seed: params.engineSeed ?? null,
    engine_gpu_memory_utilization: params.engineGpuMemoryUtilization ?? null,
    engine_mtp: params.engineMtp ?? "auto",
    engine_parallel_requests: params.engineParallelRequests ?? null,
    engine_vram_reserve_mib: params.engineVramReserveMib ?? null,
    engine_yarn_factor: params.engineYarnFactor ?? null,
  };
}

/** What a load or status response says the resident engine was launched with. */
export function engineLaunchFieldsFrom(
  response: Partial<EngineLaunchFields>,
): EngineLaunchFields {
  return {
    engine_kv_cache_dtype: response.engine_kv_cache_dtype ?? "auto",
    engine_seed: response.engine_seed ?? null,
    engine_gpu_memory_utilization:
      response.engine_gpu_memory_utilization ?? null,
    engine_mtp: response.engine_mtp ?? "auto",
    engine_parallel_requests: response.engine_parallel_requests ?? null,
    engine_vram_reserve_mib: response.engine_vram_reserve_mib ?? null,
    engine_yarn_factor: response.engine_yarn_factor ?? null,
  };
}
