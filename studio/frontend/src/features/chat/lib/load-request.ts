// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ggufOnManagedEngine } from "../../../lib/managed-engine.ts";
import { isRuntimeId } from "../../settings/api/llama-runtime-payload.ts";
import type { LoadModelRequest } from "../types/api";
import { preserveNamedGpuSelection, type GpuIndexKind } from "../../../hooks/gpu-selection";
import {
  type ServerTuningValues,
  serverTuningLoadPayload,
} from "./server-tuning-fields";

export interface LlamaServerLoadSettings extends ServerTuningValues {
  llamaRuntimeId?: string;
  /** A load/validate constraint, never saved in per-model or portable settings. */
  expectedLlamaRuntimeRevision?: string;
  selectedGpuIds?: number[] | null;
  selectedGpuIndexKind?: GpuIndexKind | null;
  reasoningBudget?: number | null;
  reasoningBudgetMessage?: string | null;
  nBatch?: number | null;
  nUbatch?: number | null;
  /** undefined keeps saved list */
  llamaExtraArgs?: string[] | null;
}

// Omit blank: null strips inherited flags
export function llamaServerLoadFields(
  settings: LlamaServerLoadSettings,
  target: {
    isGguf: boolean;
    isDiffusion: boolean;
    isMlx?: boolean;
    engine?: unknown;
  },
): Partial<LoadModelRequest> {
  const llamaServer = target.isGguf && !target.isDiffusion;
  const engramTable = llamaServer && !ggufOnManagedEngine(true, target.engine);
  const namedRuntimeScope = llamaServer && (target.engine == null || target.engine === "auto");
  if (namedRuntimeScope && settings.llamaRuntimeId !== undefined && !isRuntimeId(settings.llamaRuntimeId)) {
    throw new Error("Invalid selected llama.cpp runtime");
  }
  const namedGpu = namedRuntimeScope
    ? preserveNamedGpuSelection(settings.llamaRuntimeId, settings.selectedGpuIds, settings.selectedGpuIndexKind)
    : undefined;
  if (namedGpu?.ids && namedGpu.indexKind === null) {
    throw new Error("GPU selection has no verified index namespace. Reopen Run Settings and select the device again.");
  }
  // MLX enforces the budget itself, per reply.
  const budgeted = llamaServer || (target.isMlx === true && !target.isDiffusion);
  const mlx = target.isMlx === true && !target.isDiffusion;
  return {
    ...(namedRuntimeScope && settings.llamaRuntimeId !== undefined
      ? { llama_runtime_id: settings.llamaRuntimeId,
          ...(settings.expectedLlamaRuntimeRevision ? { expected_llama_runtime_revision: settings.expectedLlamaRuntimeRevision } : {}) }
      : {}),
    ...(namedGpu?.ids && namedGpu.indexKind ? { expected_gpu_index_kind: namedGpu.indexKind } : {}),
    reasoning_budget: budgeted ? (settings.reasoningBudget ?? -1) : -1,
    reasoning_budget_message: budgeted
      ? (settings.reasoningBudgetMessage ?? "")
      : "",
    ...((target.isGguf || mlx) && settings.nBatch != null
      ? { n_batch: settings.nBatch }
      : {}),
    ...((target.isGguf || mlx) && settings.nUbatch != null
      ? { n_ubatch: settings.nUbatch }
      : {}),
    ...(llamaServer
      ? serverTuningLoadPayload(
          engramTable ? settings : { ...settings, engramPrecision: null },
        )
      : {}),
    ...(mlx && settings.cacheRam != null ? { cache_ram: settings.cacheRam } : {}),
    ...(llamaServer && settings.llamaExtraArgs !== undefined
      ? // biome-ignore lint/style/useNamingConvention: API schema
        { llama_extra_args: settings.llamaExtraArgs ?? [] }
      : {}),
  };
}

/** Preserve the selected named bundle between validation and the actual launch. */
export function validatedLlamaRuntimeRevision(
  request: { llama_runtime_id?: string; expected_llama_runtime_revision?: string },
  validation: { llama_runtime_id?: string | null; llama_runtime_revision?: string | null },
): string | undefined {
  const selected = request.llama_runtime_id;
  if (!selected || selected === "default") {
    return undefined;
  }
  const revision = validation.llama_runtime_revision;
  if (validation.llama_runtime_id !== selected || !revision || !/^[0-9a-f]{64}$/.test(revision)
    || (request.expected_llama_runtime_revision && request.expected_llama_runtime_revision !== revision)) {
    throw new Error("Selected llama.cpp runtime changed or is unavailable. Reopen Run Settings and try again.");
  }
  return revision;
}

export function wireLoadRequest(
  payload: LoadModelRequest,
  hfToken: string | null,
) {
  return {
    ...payload,
    hf_token: hfToken,
    native_path_lease: payload.nativePathLease ?? null,
    nativePathLease: undefined,
  };
}

export function validateRequestBody(
  payload: LoadModelRequest,
  hfToken: string | null,
) {
  return {
    ...wireLoadRequest(payload, hfToken),
    engine: payload.engine ?? "auto",
    engine_precision: payload.engine_precision ?? "auto",
    engine_parallelism: payload.engine_parallelism ?? "tensor",
    engine_kv_cache_dtype: payload.engine_kv_cache_dtype ?? "auto",
    tensor_parallel: payload.tensor_parallel ?? false,
    disable_vision: payload.disable_vision ?? false,
    reasoning_budget: payload.reasoning_budget ?? -1,
    reasoning_budget_message: payload.reasoning_budget_message ?? "",
  };
}
