// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Chat's Run Settings are the source of truth: every sweep row loads what the sheet
// shows, changed only in the field that row varies.

import {
  type InferenceStatusResponse,
  applyActiveModelStatusToStore,
  getInferenceStatus,
  isExternalModelId,
  isSpeechOnlyStatus,
  type loadModel,
  resolveInferenceCheckpointId,
  useChatRuntimeStore,
} from "@/features/chat";
import { benchmarkFetch, requireBenchmarkAccount } from "../lib/benchmark-account";
import { servedCheckpoint } from "@/features/hub";
import {
  currentRuntimePerModelConfig,
  resolvePickConfig,
  resolveResidentInitialConfig,
} from "@/features/model-picker";
import { loadManagedLlamaFlags } from "@/features/model-picker/api/llama-flags";
import { useMemo } from "react";
import { useShallow } from "zustand/react/shallow";
import { type BaseSetting, fmtTokens } from "../lib/bench-math";

type LoadModelRequest = Parameters<typeof loadModel>[0];
type ChatState = ReturnType<typeof useChatRuntimeStore.getState>;

const SPEC_LABEL: Record<string, string> = {
  auto: "Auto",
  off: "Off",
  mtp: "MTP",
  ngram: "Ngram",
  "mtp+ngram": "MTP+Ngram",
  dspark: "DSpark",
  dflash: "DFlash",
};

/** A blank reads as the page shows it: Auto, plus what the server is running when that is known. */
function orAuto(v: number | string | null | undefined, served?: number | string | null): string {
  return String(v ?? (served == null ? "Auto" : `Auto (${served})`));
}

/** A model a run loads instead of the one chat has. */
export interface OtherModel {
  id: string;
  variant: string | null;
}

function savedConfig({ id, variant }: OtherModel) {
  const own = resolveResidentInitialConfig(id, variant);
  return own.remembered ? own.config : null;
}

/** Vision off belongs to a model: like chat, another one loads with vision unless it was turned off there. */
async function visionOffFor(model: OtherModel): Promise<boolean> {
  const saved = await resolvePickConfig(model.id, model.id, model.variant, () => savedConfig(model));
  return saved?.disableVision ?? false;
}

const LOAD_MODE_LABEL: Record<string, string> = { none: "None", dio: "DirectIO" };

/**
 * `ownModel` false: the rows load another model, so nothing read from chat's own server applies.
 * `sent` is the load a run builds its rows on, which knows a size this tab forgot.
 */
export function chatSettings(
  s: ChatState,
  ownModel = true,
  sent?: Pick<LoadModelRequest, "max_seq_length" | "n_parallel" | "disable_vision">,
  visionOff = sent ? sent.disable_vision : s.disableVision,
): BaseSetting[] {
  const context = sent ? sent.max_seq_length : s.customContextLength;
  const spec = s.speculativeType ?? "auto";
  const { reasoningBudget, reasoningBudgetMessage } = currentRuntimePerModelConfig();
  const served = <T,>(v: T): T | null => (ownModel ? v : null);
  const rows: BaseSetting[] = [
    {
      field: "max_seq_length",
      label: "Context",
      value: context ? fmtTokens(context) : "Auto",
    },
    {
      field: "cache_type_kv",
      label: "KV Cache Dtype",
      value: orAuto(s.kvCacheDtype, served(s.loadedEffectiveKvCacheDtype)),
    },
    {
      field: "speculative_type",
      label: "Speculative Decoding",
      value: SPEC_LABEL[spec] ?? spec,
    },
    {
      field: "spec_draft_n_max",
      label: "Draft Tokens",
      value: orAuto(s.specDraftNMax),
    },
    {
      field: "n_parallel",
      label: "Parallel Slots",
      value: orAuto(sent ? (sent.n_parallel ?? null) : s.nParallel, served(s.loadedParallelSlots)),
    },
    {
      field: "n_batch",
      label: "Batch Size",
      value: orAuto(s.nBatch, served(s.loadedEffectiveNBatch)),
    },
    {
      field: "n_ubatch",
      label: "Micro-batch Size",
      value: orAuto(s.nUbatch, served(s.loadedEffectiveNUbatch)),
    },
    {
      field: "tensor_parallel",
      label: "Tensor Parallelism",
      value: s.tensorParallel ? "on" : "off",
    },
    {
      field: "disable_vision",
      label: "Vision",
      value: visionOff ? "off" : "on",
    },
    {
      field: "reasoning_budget",
      label: "Reasoning Budget",
      value: reasoningBudget === -1 ? "unlimited" : String(reasoningBudget),
    },
    {
      field: "gpu_memory_mode",
      label: "GPU Memory",
      value:
        s.gpuMemoryMode === "manual"
          ? `Manual · ${s.gpuLayers < 0 ? "auto" : s.gpuLayers} layers${s.nCpuMoe ? ` · ${s.nCpuMoe} MoE on CPU` : ""}`
          : "Default",
    },
  ];
  if (reasoningBudgetMessage)
    rows.push({
      field: "reasoning_budget_message",
      label: "Reasoning Budget Message",
      value: reasoningBudgetMessage,
    });
  if (ownModel && s.chatTemplateOverride?.trim())
    rows.push({ field: "chat_template_override", label: "Chat Template", value: "Custom" });
  if (ownModel && s.engramPrecision != null)
    rows.push({ field: "engram_precision", label: "Engram Table", value: s.engramPrecision });
  rows.push(
    {
      field: "spec_draft_cache_type",
      label: "Spec Decoding KV Cache Dtype",
      value: s.specDraftCacheDtype ?? "same as KV",
    },
    {
      field: "gpu_ids",
      label: "GPUs",
      value: s.selectedGpuIds?.length ? s.selectedGpuIds.join(", ") : "Auto",
    },
    {
      field: "tensor_split",
      label: "Split Ratio",
      value: s.splitRatio ? String(s.splitRatio) : "Auto",
    },
    {
      field: "load_mode",
      label: "Mmap/Mlock",
      value: LOAD_MODE_LABEL[s.loadMode ?? ""] ?? orAuto(s.loadMode),
    },
    {
      field: "ctx_checkpoints",
      label: "Checkpoints",
      value: orAuto(s.ctxCheckpoints),
    },
    {
      field: "cache_ram",
      label: "Cache RAM",
      value: s.cacheRam == null ? "Auto" : `${s.cacheRam} MiB`,
    },
  );
  const extra = s.loadedLlamaExtraArgs ?? [];
  rows.push({
    field: "llama_extra_args",
    label: "Extra Arguments",
    value: extra.length ? extra.join(" ") : "none",
  });
  const p = s.params;
  rows.push(
    {
      field: "temperature",
      label: "Temperature",
      value: String(p.temperature),
    },
    { field: "top_p", label: "Top P", value: String(p.topP) },
    { field: "top_k", label: "Top K", value: String(p.topK) },
    {
      field: "min_p",
      label: "Min P",
      value:
        p.minPMode === "server-default" ? "server default" : String(p.minP),
    },
    {
      field: "repetition_penalty",
      label: "Repetition Penalty",
      value: String(p.repetitionPenalty),
    },
    {
      field: "presence_penalty",
      label: "Presence Penalty",
      value: String(p.presencePenalty),
    },
  );
  return rows;
}

export function useChatSettings(other: OtherModel | null = null): BaseSetting[] {
  const id = other?.id;
  const variant = other?.variant ?? null;
  const visionOff = useMemo(
    () => (id ? (savedConfig({ id, variant })?.disableVision ?? false) : undefined),
    [id, variant],
  );
  return useChatRuntimeStore(
    useShallow((s) =>
      chatSettings(s, !other, undefined, visionOff).map((b) => `${b.field}\u0000${b.label}\u0000${b.value}`),
    ),
  ).map((row) => {
    const [field, label, value] = row.split("\u0000");
    return { field, label, value };
  });
}

export interface ChatSampling {
  temperature: number;
  top_p: number;
  top_k: number;
  min_p?: number;
  repetition_penalty: number;
  presence_penalty: number;
}

/** Chat's sampling, sent with every benchmark generation: MTP acceptance moves with it. */
export function chatSampling(s: ChatState): ChatSampling {
  const p = s.params;
  return {
    temperature: p.temperature,
    top_p: p.topP,
    top_k: p.topK,
    ...(p.minPMode === "server-default" ? {} : { min_p: p.minP }),
    repetition_penalty: p.repetitionPenalty,
    presence_penalty: p.presencePenalty,
  };
}

/** Chat's own model. With several kept loaded, an unqualified status describes the primary one. */
export function getChatModelStatus(signal?: AbortSignal): Promise<InferenceStatusResponse> {
  const { loadedModels, params, activeGgufVariant } = useChatRuntimeStore.getState();
  const selected = params.checkpoint;
  return getInferenceStatus(
    signal,
    selected && !isExternalModelId(selected)
      ? servedCheckpoint(loadedModels, selected, activeGgufVariant)
      : undefined,
    benchmarkFetch,
  );
}

/** The name the server matches a load by, so its status comes from the slot that took it. */
export function loadedModelKey(path: string, variant: string | null | undefined): string {
  return variant ? `${path}:${variant}` : path;
}

/**
 * Chat's sheet takes the loaded model's settings when Chat reads the status. Benchmarks does the
 * same, for a tab opened here and for a model reloaded elsewhere. Unsaved edits stay.
 */
export async function adoptLoadedModel(
  status: InferenceStatusResponse,
  isCurrent?: () => boolean,
): Promise<boolean> {
  // Saved settings first, or hydrating them later would overwrite the model's.
  await useChatRuntimeStore.getState().hydratePersistedSettings();
  if (isCurrent && !isCurrent()) return false;
  requireBenchmarkAccount();
  const s = useChatRuntimeStore.getState();
  const checkpoint = s.params.checkpoint;
  const id = resolveInferenceCheckpointId(status);
  const variant = status.gguf_variant ?? null;
  if (!id || status.loading?.length || isSpeechOnlyStatus(status)) return true;
  if (isExternalModelId(checkpoint)) return true;
  if (id !== checkpoint || variant !== (s.activeGgufVariant ?? null)) s.setCheckpoint(id, variant);
  applyActiveModelStatusToStore(status, {
    previousCheckpoint: checkpoint,
    previousGgufVariant: s.activeGgufVariant,
    adoptingExistingServerModel: checkpoint === "",
  });
  return true;
}

/** Slots the server was asked for that chat no longer has: a refreshed tab blanks an unsaved count.
 *  Null when it is the default, which has to stay Auto. */
async function forgottenSlots(status: InferenceStatusResponse): Promise<number | null> {
  const asked = status.requested_parallel_slots;
  if (asked == null) return null;
  const limits = await loadManagedLlamaFlags();
  if (!limits?.defaultParallelSlots || limits.parallelSlotsClamped) return null;
  return asked === limits.defaultParallelSlots ? null : asked;
}

/**
 * The load chat would send for the loaded model with its sheet as it stands now. `ownModel` false
 * loads another model with chat's settings, minus those that only fit chat's own.
 */
export async function chatBaseLoad(
  status: InferenceStatusResponse,
  ownModel = true,
): Promise<LoadModelRequest> {
  const s = useChatRuntimeStore.getState();
  // The budget as asked for: sending what the environment made of it would pin that on the model.
  const { reasoningBudget, reasoningBudgetMessage } = currentRuntimePerModelConfig();
  const base: LoadModelRequest = {
    model_path: status.active_model ?? "",
    gguf_variant: status.gguf_variant ?? s.activeGgufVariant ?? null,
    hf_token: null,
    load_in_4bit: true,
    is_lora: false,
    max_seq_length: s.customContextLength ?? 0,
    cache_type_kv: s.kvCacheDtype,
    speculative_type: s.speculativeType,
    spec_draft_n_max: s.specDraftNMax,
    n_parallel: s.nParallel,
    reasoning_budget: reasoningBudget,
    reasoning_budget_message: reasoningBudgetMessage,
    llama_extra_args: [...(s.loadedLlamaExtraArgs ?? [])],
    tensor_parallel: s.tensorParallel,
    disable_vision: ownModel
      ? s.disableVision
      : await visionOffFor({ id: status.active_model ?? "", variant: status.gguf_variant ?? null }),
    gpu_memory_mode: s.gpuMemoryMode,
    gpu_layers: s.gpuLayers,
    n_cpu_moe: s.nCpuMoe,
  };
  // Omitted when blank, as chat does: a null counts as set and strips inherited values.
  if (s.nBatch != null) base.n_batch = s.nBatch;
  if (s.nUbatch != null) base.n_ubatch = s.nUbatch;
  if (s.loadMode != null) base.load_mode = s.loadMode;
  if (s.specDraftCacheDtype != null)
    base.spec_draft_cache_type = s.specDraftCacheDtype;
  if (s.ctxCheckpoints != null) base.ctx_checkpoints = s.ctxCheckpoints;
  if (s.cacheRam != null) base.cache_ram = s.cacheRam;
  if (s.splitRatio) base.tensor_split = s.splitRatio;
  if (s.selectedGpuIds?.length) base.gpu_ids = s.selectedGpuIds;
  // Left out, the server drops them, and chat then clears its own copy from the status.
  if (ownModel) {
    if (s.chatTemplateOverride?.trim())
      base.chat_template_override = s.chatTemplateOverride;
    if (s.engramPrecision != null) base.engram_precision = s.engramPrecision;
    // Chat reads Auto for a size it didn't save, and Auto can come back at the model's maximum.
    if (s.customContextLength == null && s.loadedCustomContextLength == null)
      base.max_seq_length = status.requested_context_length ?? 0;
    base.n_parallel ??= await forgottenSlots(status);
  }
  return base;
}
