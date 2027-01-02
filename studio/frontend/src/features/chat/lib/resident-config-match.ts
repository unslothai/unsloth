// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PerModelConfig } from "@/features/model-picker";
import {
  normalizeMlxKvQuant,
  normalizeMlxOffload,
  sameEngramPrecision,
} from "@/features/model-picker/model-config/per-model-config";

import {
  parseGpuLayersOverride,
  resolveTensorParallel,
  stripManagedOffloadFlags,
} from "./llama-extra-args-normalize";
import { reconcileTensorSplit } from "@/hooks/gpu-tensor-split";
import type { GpuIndexKind } from "@/hooks/gpu-selection";
import {
  mlxSpeculativeMode,
  resolveSpeculativeType,
} from "@/lib/speculative-modes";

import type { InferenceStatusResponse } from "../types/api";
import { isGgufEngine, isManagedEngineId, isStackEngine } from "../../../lib/managed-engine.ts";
import { isCpuFallbackReason, plannedGpuMemoryMode } from "./gpu-placement";

type ResidentRuntime = Pick<
  InferenceStatusResponse,
  | "engine"
  | "engine_parallelism"
  | "engine_precision"
  | "engine_kv_cache_dtype"
  | "engine_seed"
  | "engine_gpu_memory_utilization"
  | "engine_mtp"
  | "engine_parallel_requests"
  | "engine_vram_reserve_mib"
  | "load_in_4bit"
  | "context_length"
  | "requested_context_length"
  | "cache_type_kv"
  | "mlx_kv_quant_requested"
  | "mlx_int8_prefill_requested"
  | "mlx_ane_prefill_requested"
  | "mlx_fast_verify_requested"
  | "mlx_preserve_dtype"
  | "mlx_offload"
  | "speculative_type"
  | "spec_draft_n_max"
  | "spec_draft_model"
  | "requested_parallel_slots"
  | "requested_n_batch"
  | "requested_n_ubatch"
  | "requested_load_mode"
  | "requested_spec_draft_cache_type"
  | "requested_ctx_checkpoints"
  | "reasoning_budget"
  | "reasoning_budget_message"
  | "requested_reasoning_budget"
  | "requested_reasoning_budget_message"
  | "reasoning_budget_without_reload"
  | "requested_cache_ram"
  | "tensor_parallel"
  | "disable_vision"
  | "engram_precision"
  | "chat_template_override"
  | "requested_llama_extra_args"
  | "gpu_memory_mode"
  | "gpu_layers"
  | "n_cpu_moe"
  | "requested_gpu_ids"
  | "gpu_ids"
  | "is_gguf"
  | "is_mlx"
  | "is_diffusion"
  | "diffusion_requested_ngl"
  | "diffusion_split_supported"
  | "tensor_parallel_dropped_by_arch_gate"
  | "gpu_placement_paravirtual"
  | "tensor_split"
  | "cpu_fallback_reason"
  | "spec_fallback_reason"
>;

function sameList(
  left: readonly (string | number)[] | null | undefined,
  right: readonly (string | number)[] | null | undefined,
): boolean {
  const a = left ?? [];
  const b = right ?? [];
  return a.length === b.length && a.every((item, index) => item === b[index]);
}

/** Order decides which card is used first. */
function sameGpuPlacement(
  left: readonly number[] | null | undefined,
  right: readonly number[] | null | undefined,
): boolean {
  return sameList(left ?? [], right ?? []);
}

export type StandingConfigDefaults = {
  speculativeType: string | null;
  gpuMemoryMode: "auto" | "manual";
  gpuLayers: number;
  nCpuMoe: number;
  /** Reconcile ids first: physical and Vulkan numbering differ. */
  reconcileGpuIds: (
    ids: number[] | null,
    savedIndexKind: GpuIndexKind | null | undefined,
  ) => number[] | null;
  defaultEngineGpuIds?: number[];
  resolveContextLength: (customContextLength: number | null) => number;
  parallelSlots: number | null;
  splitRatio: number[] | null;
  normalizeSpeculative: (value: string | null | undefined) => string | null;
};

function readsNoLoadSwitches(s: ResidentRuntime): boolean {
  return s.is_gguf === false && s.is_mlx !== true;
}

type SettingCheck = {
  placement?: true;
  mlxComparable?: true;
  ggufPlacement?: true;
  diffusionOnly?: true;
  chatOnly?: true;
  pinned: (config: PerModelConfig) => boolean;
  agrees: (
    config: PerModelConfig,
    status: ResidentRuntime,
    standing: StandingConfigDefaults,
  ) => boolean;
};

/** Retried by the backend on an identical load (_runtime_matches_intent). */
const RETRYABLE_SPEC_FALLBACKS = new Set([
  "drafter_not_found",
  "drafter_unloadable",
  "binary_no_mtp",
  "binary_outdated",
]);

const BINARY_SPEC_FALLBACKS = new Set(["binary_no_mtp", "binary_outdated"]);

const SPECULATIVE_MODES = new Set([
  "auto",
  "mtp",
  "mtp+ngram",
  "dspark",
  "dflash",
]);

export function residentSpeculativeNeedsRepair(
  status: Pick<
    InferenceStatusResponse,
    | "spec_fallback_reason"
    | "spec_fallback_binary_changed"
    | "spec_probe_retry_pending"
    | "spec_dflash_retry_pending"
    | "spec_dspark_sidecar_absent"
    | "spec_drafter_kind"
    | "is_mlx"
  >,
  resolvedSpeculativeType: string | null,
  sendsGgufPath = false,
): boolean {
  if (status.is_mlx === true) {
    return false;
  }
  const mode = resolvedSpeculativeType ?? "auto";
  if (status.spec_probe_retry_pending === true) {
    return true;
  }
  if (
    status.spec_dflash_retry_pending === true &&
    (mode === "auto" || mode === "dflash")
  ) {
    return true;
  }
  const modeCanRepair =
    SPECULATIVE_MODES.has(mode) ||
    (mode === "ngram" && status.spec_fallback_reason === "binary_outdated");
  if (
    !RETRYABLE_SPEC_FALLBACKS.has(status.spec_fallback_reason ?? "") ||
    !modeCanRepair
  ) {
    return false;
  }
  if (status.spec_fallback_reason === "drafter_not_found") {
    // Backend retries this only with no gguf_path, so a standalone file dedupes.
    if (sendsGgufPath) {
      return false;
    }
    if (status.spec_drafter_kind === "dflash") {
      return false;
    }
    if (
      status.spec_drafter_kind === "dspark" &&
      status.spec_dspark_sidecar_absent === true
    ) {
      return false;
    }
  }
  // Only false settles it; older backends omit the field.
  return !(
    BINARY_SPEC_FALLBACKS.has(status.spec_fallback_reason ?? "") &&
    status.spec_fallback_binary_changed === false
  );
}

const requestedGpuMemoryMode = (
  config: PerModelConfig,
  standing: StandingConfigDefaults,
): "auto" | "manual" => {
  const mode = config.gpuMemoryMode ?? standing.gpuMemoryMode;
  // The load refuses unreadable layers, so the mode is taken as given.
  if (parseGpuLayersOverride(config.llamaExtraArgs).kind === "invalid") return mode;
  const layers = manualGpuLayers(config, standing);
  if (mode !== "manual" || layers >= 0) return mode;
  return plannedGpuMemoryMode(
    mode,
    layers,
    standing.reconcileGpuIds(config.selectedGpuIds ?? null, config.selectedGpuIndexKind),
  );
};

const cleanTemplate = (value: string | null | undefined): string | null =>
  value?.trim() ? value : null;

const SETTING_CHECKS: SettingCheck[] = [
  {
    pinned: () => true,
    agrees: (c, s, standing) =>
      standing.resolveContextLength(c.customContextLength ?? null) ===
      (s.requested_context_length ?? 0),
  },
  {
    pinned: () => true,
    agrees: (c, s) => (c.kvCacheDtype ?? null) === (s.cache_type_kv ?? null),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      (c.mlxKvQuant ?? null) === normalizeMlxKvQuant(s.mlx_kv_quant_requested),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      Boolean(c.mlxInt8Prefill) === (s.mlx_int8_prefill_requested === true),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      Boolean(c.mlxAnePrefill) === (s.mlx_ane_prefill_requested === true),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      Boolean(c.mlxFastVerify) === (s.mlx_fast_verify_requested === true),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      Boolean(c.mlxPreserveDtype) === (s.mlx_preserve_dtype === true),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      (c.mlxPleOffload ?? null) === normalizeMlxOffload(s.mlx_offload?.ple?.requested),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      (c.mlxExpertOffload ?? null) === normalizeMlxOffload(s.mlx_offload?.experts?.requested),
  },
  {
    // Unset resolves to the standing preference, as the load sends.
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s, standing) => {
      const unset = resolveSpeculativeType(
        null,
        standing.speculativeType ?? "auto",
        s.is_mlx === true,
      );
      const mode = (value: string | null | undefined) => {
        const resolved = standing.normalizeSpeculative(value) ?? unset;
        return s.is_mlx === true ? mlxSpeculativeMode(resolved) : resolved;
      };
      return mode(c.speculativeType) === mode(s.speculative_type);
    },
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) => (c.specDraftModel ?? null) === (s.spec_draft_model ?? null),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      // After MTP-free recovery null means unknown; let /load decide.
      s.spec_fallback_reason !== "runtime_error" &&
      (c.specDraftNMax ?? null) === (s.spec_draft_n_max ?? null),
  },
  {
    chatOnly: true,
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s, standing) =>
      (c.nParallel ?? standing.parallelSlots) ===
      (s.requested_parallel_slots ?? standing.parallelSlots),
  },
  {
    chatOnly: true,
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      readsNoLoadSwitches(s) ||
      (c.nBatch ?? null) === (s.requested_n_batch ?? null),
  },
  {
    chatOnly: true,
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      readsNoLoadSwitches(s) ||
      (c.nUbatch ?? null) === (s.requested_n_ubatch ?? null),
  },
  {
    chatOnly: true,
    pinned: () => true,
    agrees: (c, s) => (c.loadMode ?? null) === (s.requested_load_mode ?? null),
  },
  {
    chatOnly: true,
    pinned: () => true,
    agrees: (c, s) =>
      (c.specDraftCacheDtype ?? null) ===
      (s.requested_spec_draft_cache_type ?? null),
  },
  {
    chatOnly: true,
    pinned: () => true,
    agrees: (c, s) =>
      (c.ctxCheckpoints ?? null) === (s.requested_ctx_checkpoints ?? null),
  },
  {
    chatOnly: true,
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      readsNoLoadSwitches(s) ||
      // MLX has no unlimited prompt cache: it loads -1 as the default.
      ((s.is_mlx === true && (c.cacheRam ?? 0) < 0 ? null : c.cacheRam) ?? null) ===
        (s.requested_cache_ram ?? null),
  },
  {
    // Status echoes the effective budget: env-set servers may read as a reload.
    chatOnly: true,
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      readsNoLoadSwitches(s) ||
      (c.reasoningBudget ?? -1) ===
        (s.requested_reasoning_budget ?? s.reasoning_budget ?? -1),
  },
  {
    chatOnly: true,
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      readsNoLoadSwitches(s) ||
      (c.reasoningBudgetMessage ?? "") ===
        (s.requested_reasoning_budget_message ??
          s.reasoning_budget_message ??
          ""),
  },
  {
    pinned: () => true,
    agrees: (c, s) =>
      resolveTensorParallel(c.llamaExtraArgs, c.tensorParallel) ===
        (s.tensor_parallel ?? false) ||
      s.gpu_placement_paravirtual === true ||
      (resolveTensorParallel(c.llamaExtraArgs, c.tensorParallel) &&
        s.tensor_parallel !== true &&
        s.tensor_parallel_dropped_by_arch_gate === true),
  },
  {
    chatOnly: true,
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      readsNoLoadSwitches(s) || c.disableVision === (s.disable_vision ?? false),
  },
  {
    chatOnly: true,
    pinned: () => true,
    agrees: (c, s) => sameEngramPrecision(c.engramPrecision, s.engram_precision),
  },
  {
    mlxComparable: true,
    pinned: () => true,
    agrees: (c, s) =>
      isManagedEngineId(s.engine) ||
      cleanTemplate(c.chatTemplateOverride) ===
        cleanTemplate(s.chat_template_override),
  },
  {
    // undefined: never read; null: cleared, matches only no pass-through args.
    chatOnly: true,
    pinned: (c) => c.llamaExtraArgs !== undefined,
    agrees: (c, s, standing) =>
      // A Manual load drops its offload flags; one planned as Default keeps them.
      sameList(
        (c.gpuMemoryMode ?? standing.gpuMemoryMode) === "manual" &&
          (s.gpu_memory_mode ?? "manual") === "manual"
          ? stripManagedOffloadFlags(c.llamaExtraArgs)
          : c.llamaExtraArgs,
        s.requested_llama_extra_args,
      ),
  },
  {
    placement: true,
    ggufPlacement: true,
    pinned: () => true,
    agrees: (c, s, standing) =>
      requestedGpuMemoryMode(c, standing) ===
        plannedGpuMemoryMode(
          s.gpu_memory_mode ?? standing.gpuMemoryMode,
          s.gpu_layers ?? standing.gpuLayers,
          s.requested_gpu_ids,
        ) &&
      // A Manual load without its own arguments drops the offload flags of the running model.
      (c.llamaExtraArgs !== undefined ||
        (c.gpuMemoryMode ?? standing.gpuMemoryMode) !== "manual" ||
        sameList(
          stripManagedOffloadFlags(s.requested_llama_extra_args),
          s.requested_llama_extra_args,
        )),
  },
  {
    placement: true,
    ggufPlacement: true,
    pinned: () => true,
    agrees: (c, s, standing) =>
      requestedGpuMemoryMode(c, standing) !== "manual" ||
      requestedGpuLayers(c, standing) === (s.gpu_layers ?? standing.gpuLayers),
  },
  {
    placement: true,
    ggufPlacement: true,
    pinned: () => true,
    agrees: (c, s, standing) =>
      requestedGpuMemoryMode(c, standing) !== "manual" ||
      requestedGpuLayers(c, standing) < 0 ||
      (c.nCpuMoe ?? standing.nCpuMoe) === (s.n_cpu_moe ?? standing.nCpuMoe),
  },
  {
    placement: true,
    pinned: () => true,
    agrees: (c, s, standing) => {
      const reconciled = standing.reconcileGpuIds(
        c.selectedGpuIds ?? null,
        c.selectedGpuIndexKind,
      );
      // Diffusion reports a fitting pick's lowest id, else the whole sorted pick.
      const picks: (number[] | null)[] =
        s.is_diffusion === true && reconciled?.length
          ? [[Math.min(...reconciled)], [...reconciled].sort((a, b) => a - b)]
          : [reconciled];
      if (picks.some((pick) => sameGpuPlacement(pick, s.requested_gpu_ids))) {
        return true;
      }
      // Fitting may narrow the pick, so either pool matches.
      return (
        Boolean(s.gpu_ids?.length) &&
        picks.some((pick) => sameGpuPlacement(pick, s.gpu_ids))
      );
    },
  },
  {
    placement: true,
    ggufPlacement: true,
    pinned: () => true,
    agrees: (c, s, standing) => {
      const split = c.tensorSplit !== undefined
        ? reconcileTensorSplit(
            c.tensorSplit,
            c.selectedGpuIds,
            standing.reconcileGpuIds(c.selectedGpuIds ?? null, c.selectedGpuIndexKind),
          )
        : standing.splitRatio;
      return (s.gpu_memory_mode === "auto" && split == null) || sameList(split, s.tensor_split);
    },
  },
  {
    pinned: (c) => c.llamaExtraArgs !== undefined,
    agrees: (c, _s, standing) =>
      requestedGpuMemoryMode(c, standing) !== "manual" ||
      parseGpuLayersOverride(c.llamaExtraArgs).kind !== "invalid",
  },
  {
    diffusionOnly: true,
    pinned: () => true,
    agrees: (c, s, standing) => {
      const ngl = diffusionManualNgl(c, standing);
      if (ngl !== (s.diffusion_requested_ngl ?? null)) {
        return false;
      }
      return !(
        ngl !== null &&
        s.gpu_layers !== ngl &&
        s.diffusion_split_supported === true
      );
    },
  },
];

function manualGpuLayers(
  config: PerModelConfig,
  standing: StandingConfigDefaults,
): number {
  const override = parseGpuLayersOverride(config.llamaExtraArgs);
  return override.kind === "value"
    ? override.layers
    : (config.gpuLayers ?? standing.gpuLayers);
}

function requestedGpuLayers(
  config: PerModelConfig,
  standing: StandingConfigDefaults,
): number {
  return requestedGpuMemoryMode(config, standing) === "manual"
    ? manualGpuLayers(config, standing)
    : (config.gpuLayers ?? standing.gpuLayers);
}

function diffusionManualNgl(
  config: PerModelConfig,
  standing: StandingConfigDefaults,
): number | null {
  const layers = requestedGpuLayers(config, standing);
  return requestedGpuMemoryMode(config, standing) === "manual" && layers >= 0
    ? layers
    : null;
}

/** Mirrors _cpu_fallback_request_eligible, minus environment terms. */
function cpuFallbackPlacementPreserved(
  config: PerModelConfig,
  status: ResidentRuntime,
  standing: StandingConfigDefaults,
): boolean {
  if (!isCpuFallbackReason(status.cpu_fallback_reason)) {
    return false;
  }
  const mode = config.gpuMemoryMode ?? standing.gpuMemoryMode;
  const layers = config.gpuLayers ?? standing.gpuLayers;
  return (
    (mode === "auto" || (mode === "manual" && layers === 0)) &&
    !standing.reconcileGpuIds(
      config.selectedGpuIds ?? null,
      config.selectedGpuIndexKind,
    )?.length &&
    !config.tensorParallel &&
    !standing.splitRatio?.length &&
    (config.nCpuMoe ?? standing.nCpuMoe) === 0 &&
    !config.llamaExtraArgs?.length
  );
}

export function residentRuntimeMatchesConfig(
  status: ResidentRuntime,
  config: PerModelConfig | null | undefined,
  standing: StandingConfigDefaults,
): boolean {
  if (!config) {
    return true;
  }
  if ((status.engine ?? "auto") !== (config.engine ?? "auto")) return false;
  if (
    (status.engine ?? "auto") === "auto" &&
    typeof status.load_in_4bit === "boolean" &&
    status.load_in_4bit !== (config.loadIn4bit !== false)
  )
    return false;
  if (
    status.engine === "strata" &&
    ((status.engine_mtp ?? "auto") !== (config.engineMtp ?? "auto") ||
      (status.engine_parallel_requests ?? null) !==
        (config.engineParallelRequests ?? null) ||
      (status.engine_vram_reserve_mib ?? null) !== (config.engineVramReserveMib ?? null))
  )
    return false;
  if (isManagedEngineId(status.engine) && status.is_gguf !== true) {
    if (
      isStackEngine(status.engine) &&
      ((status.engine_precision ?? "auto") !== (config.enginePrecision ?? "auto") ||
      (status.engine_parallelism ?? "tensor") !== (config.engineParallelism ?? "tensor") ||
      (status.engine_kv_cache_dtype ?? "auto") !==
        (config.engineKvCacheDtype ?? "auto") ||
      (status.engine_seed ?? null) !== (config.engineSeed ?? null) ||
      (status.engine_gpu_memory_utilization ?? null) !==
        (config.engineGpuMemoryUtilization ?? null))
    )
      return false;
    if (isGgufEngine(status.engine)) {
      if (
        standing.resolveContextLength(config.customContextLength ?? null) !==
        (status.requested_context_length ?? 0)
      ) {
        return false;
      }
    } else if (
      config.maxSeqLength != null &&
      config.maxSeqLength > 0 &&
      config.maxSeqLength !==
        (status.requested_context_length ?? status.context_length)
    ) {
      return false;
    }
    const requested = standing.reconcileGpuIds(
      config.selectedGpuIds ?? null,
      config.selectedGpuIndexKind,
    ) ?? standing.defaultEngineGpuIds ?? [0];
    if (
      !sameGpuPlacement(
        requested,
        status.requested_gpu_ids ?? status.gpu_ids ?? [0],
      )
    ) {
      return false;
    }
  }
  const placementPreserved =
    status.gpu_placement_paravirtual === true ||
    cpuFallbackPlacementPreserved(config, status, standing);
  const diffusion = status.is_diffusion === true;
  return SETTING_CHECKS.every(
    (check) =>
      (status.is_gguf === false && !check.mlxComparable) ||
      (diffusion && check.chatOnly) ||
      (diffusion && check.ggufPlacement) ||
      (!diffusion && check.diffusionOnly) ||
      (check.placement && placementPreserved) ||
      !check.pinned(config) ||
      check.agrees(config, status, standing),
  );
}

export function takesOnlyNewReasoningBudget<Status extends ResidentRuntime>(
  status: Status,
  config: PerModelConfig,
  matches: (status: Status) => boolean,
): boolean {
  return (
    status.reasoning_budget_without_reload === true &&
    !matches(status) &&
    matches({
      ...status,
      requested_reasoning_budget: config.reasoningBudget ?? -1,
      requested_reasoning_budget_message: config.reasoningBudgetMessage ?? "",
    })
  );
}
