// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isDisplacedChatSelection } from "@/features/chat/lib/displaced-chat-model";
import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import { modelErrorToast } from "@/lib/model-error-toast";
import {
  engineDisplayName,
  engineForModel,
  ggufOnManagedEngine,
  isGgufEngine,
  loadPathForEngine,
  templateOverrideForEngine,
} from "@/lib/managed-engine";
import {
  CACHE_MISS_DOWNLOAD_DESCRIPTION,
  EMPTY_CACHE_MISS_WATCH,
  loadProgressReadsVariant,
  watchCacheMissDownload,
} from "../lib/cache-miss-download";
import { mlxRuntimeStateFrom } from "../lib/mlx-runtime-state";
import { shouldRestorePreviousModel } from "../lib/restore-previous-model";
import { llamaServerLoadFields } from "../lib/load-request";
import {
  type ServerTuningValues,
  clearedServerTuningState,
  committedMlxServerTuningState,
  committedServerTuningState,
  serverTuningLoadPayload,
} from "../lib/server-tuning-fields";
import { createElement, useCallback, useEffect, useRef, useState } from "react";
import { toast } from "@/lib/toast";
import { evictedSlotsFrom, resyncEvicted, toastEvicted } from "@/lib/evicted-toast";
import {
  isMultiModelRefusal,
  MULTI_MODEL_REFUSAL_TITLE,
  refusalHeadersOf,
} from "@/lib/multi-model-refusal";
import {
  engineSettingsAction,
  modelMemorySettingsAction,
} from "@/features/settings/lib/model-memory-action";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import {
  isBackendDownForDesktopUpdate,
  isSilencedDesktopUpdateFailure,
} from "@/lib/desktop-update-activity";
import {
  notifyModelLifecycle,
  subscribeModelLifecycle,
} from "@/lib/model-lifecycle-events";
import { isTranslationHeldSlot } from "@/lib/translation-models";
import { resolveSpeculativeType } from "@/lib/speculative-modes";
import {
  type TransferSample,
  appendSample,
  computeTransferStats,
} from "@/lib/transfer-stats";
import {
  confirmGgufReview,
  confirmRemoteCodeIfNeeded,
  ggufNotLoadedMessage,
} from "@/features/security";
import { defaultInferenceParams } from "../presets/preset-policy";
import {
  type ReloadHint,
  serverWideReloadRequired,
} from "../lib/server-wide-reload";
import {
  type OffloadCounts,
  expertSpillNote,
  offloadCountsFrom,
  offloadWarning,
} from "../lib/partial-offload";
import { loadFailureToastParts } from "../lib/load-failure-message";
import {
  dismissLoadFailureToasts,
  LOAD_FAILURE_TOAST_DURATION,
  trackLoadFailureToast,
} from "@/lib/load-failure-toasts";
import { isSettingsRouteAbsent } from "@/features/settings/api/settings-route-absent";
import {
  failureLogPath,
  loadFailureLogFamily,
  managedEngineFailureLogsAction,
  viewLogsAction,
} from "@/features/settings/lib/view-logs-action";
import { loadModelMemorySettings } from "@/features/settings/api/model-memory";
import { loadVramBudgetSettings } from "@/features/settings/api/vram-budget";
import { listOpenAIModels } from "@/features/settings/api/openai-models";
import { loadMultiModelEnabled } from "@/features/settings/api/multi-model";
import { loadOpenAIAutoSwitchSettings } from "@/features/settings/api/openai-auto-switch";
import {
  confirmTransformersUpgradeIfNeeded,
  useTransformersUpgradeDialogStore,
} from "@/features/transformers-upgrade";
import { consumeNativePathToken } from "@/features/native-intents/api";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the npu index pulls in its React views.
import { npuDisplayNameNow } from "@/features/npu/use-npu-display-name";
// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's React and download-manager exports.
import {
  isOllamaModelId,
  keepRecoveringCopies,
  loadingModelId,
  modelDisplayName,
  servedCheckpoint,
} from "@/features/hub/lib/model-identity";
// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's React and download-manager exports.
import { subscribeResidentStatusRefresh } from "@/features/hub/lib/resident-status-refresh";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the model-picker index pulls in chat.
import {
  localReasoningEffort,
  pinnedReasoningEnabled,
  reasoningDefaultOnLoad,
  resolveReasoningEnabledOnLoad,
} from "@/features/model-picker/components/model-selector/reasoning-enabled-pin";
import {
  beginServerModelWait,
  serverModelWaitOutstanding,
  statusPollSignal,
} from "../lib/server-model-wait";
// eslint-disable-next-line no-restricted-imports -- The hub barrel imports chat; this lifecycle leaf does not.
import { dismissStartToastsForModelSelection } from "@/features/hub/download-manager";
import { prepareHfTokenForUse } from "@/features/hf-auth";
import { modelPickRequests, type ModelPickAccount } from "../api/model-pick-requests";
import { ModelLoadDescription } from "../components/model-load-status";
import {
  getDownloadProgress,
  getGgufDownloadProgress,
  getInferenceStatus,
  getLoadProgress,
  fetchGgufStagedMetadata,
  listLoras,
  listModels,
  loadModel,
  LoadModelError,
  unloadModel,
  validateModel,
} from "../api/chat-api";
import { formatEta, formatRate } from "../utils/format-transfer";
import { showLoadWarning } from "../utils/load-warning-toast";
import {
  ownsModelLoadRun,
  releaseOwnedModelLoadRun,
} from "../utils/model-load-run";
import {
  confirmStopRunningChatsIfNeeded,
  type StopRunningChatsDecision,
} from "../utils/confirm-stop-running-chats";
import {
  requestLocalPromptQueueStop,
  requestScopedLocalPromptQueueStop,
  notifyLocalPromptQueueLoadFailed,
} from "../utils/prompt-queue-boundary";
import { cancelPreStreamRunReservations } from "../utils/pre-stream-run-reservation";
import {
  chatModelLifecycleGate,
  type ModelLifecycleLease,
} from "../utils/model-lifecycle-gate";
import {
  GPU_LAYERS_AUTO,
  forgetNewChatModel,
  isLocalModelPath,
  loadedGpuMemoryFields,
  noteLoadedModelForNewChat,
  noteLoadedModelReasoningMode,
  openChatTokens,
  pinHoldsLiveEffort,
  readLoadedStatus,
  readPersistedSpeculativeType,
  reconcilePersistedGpuIds,
  resolveToolsEnabledOnLoad,
  saveSpeculativeType,
  syncKeepModelsLoaded,
  takeEffortDisplacedByPin,
  useChatRuntimeStore,
  type LoadingModelPick,
} from "../stores/chat-runtime-store";
import { endLocalPick, trackLocalPick } from "../utils/local-pick";
import { reasoningEffortOnLoad } from "../provider-capabilities";
import {
  applyActiveModelStatusToStore,
  clampLocalReasoningEffort,
  committedReasoningBudget,
  loadedModelState,
  normalizeSpeculativeType,
  reasoningCapsFromLoad,
  resolveInferenceCheckpointId,
  tryAdoptServerActiveModel,
} from "../lib/apply-inference-status-to-store";
import {
  isIdleUnloadedStatus,
  isSpeechOnlyStatus,
} from "../lib/speech-only-status";
import {
  residentRuntimeMatchesConfig,
  residentSpeculativeNeedsRepair,
  takesOnlyNewReasoningBudget,
} from "../lib/resident-config-match";
import { pickIsLoaded, residentModelMatchesPick } from "../lib/resident-model-match";
import {
  loadedContextForParams,
  mergeBackendRecommendedInference,
  recommendedValuesForPick,
  resolveFitMaxSeqLength,
  unpinnedDefaultRequest,
  unpinnedLoadContext,
  resolveLoadMaxSeqLength,
  resolveExplicitCtxPin,
  loadRequestContextPin,
  replayMaxTokensCap,
} from "../presets/preset-policy";
import { recordLastLocalModelLoad } from "../utils/last-local-model-load";
import { loadFallbackNotice } from "../utils/mmproj-fallback";
import { resolveQwenThinkingParams } from "../utils/qwen-sampling-table";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { reconcileTensorSplit } from "@/hooks/gpu-tensor-split";
import { defaultEngineGpuIds, ensureGpuDeviceCache } from "@/hooks/use-gpu-info";
import {
  type CpuFallbackReason,
  type MmprojFallbackReason,
  type InferenceStatusResponse,
  type LoadModelRequest,
} from "../types/api";
import { isExternalModelId } from "../external-providers";
import {
  DEFAULT_MAX_SEQ_LENGTH,
  DEFAULT_PER_MODEL_CONFIG,
  isServedByMlx,
  normalizeMaxSeqLength,
  residentIsServedByMlx,
  resolveInitialConfig,
  npuLoadFields,
  savedContextPin,
  type PerModelConfig,
  loadedContextFields,
} from "@/features/model-picker/model-config/per-model-config";
import { fixedLayerContextPin } from "@/features/model-picker/model-config/estimate-context";
import {
  applyPerModelConfigToRuntime,
  currentRuntimePerModelConfig,
} from "@/features/model-picker/model-config/apply-per-model-config";
import { confirmManagedEngineIfNeeded } from "@/features/model-picker/hooks/managed-engine-offer";
import {
  invalidateLlamaFlagCatalog,
  loadManagedLlamaFlags,
} from "@/features/model-picker/api/llama-flags";
import { sanitizeStoredExtraArgs } from "@/features/model-picker/model-config/llama-extra-args";
import { usePlatformStore } from "@/config/env";
import {
  DEFAULT_ENGINE_LAUNCH_FIELDS,
  engineLaunchFieldsFromParams,
  nonStackEngineFields,
} from "../lib/engine-launch-fields";
import type {
  ChatLoraSummary,
  ChatModelRow,
} from "../types/runtime";

type LoadingModelState = {
  id: string;
  displayName: string;
  isDownloaded?: boolean;
  isCachedLora?: boolean;
  ggufVariant?: string | null;
  nativePathToken?: string | null;
};

type ActiveModelLoadRun = {
  attemptId: number;
  intentId: number;
  abortController: AbortController;
  requestId: string;
  /** /unload must name this /load model_path. */
  loadAttemptPath: string | null;
  cancelPromise: Promise<boolean> | null;
  rollbackCheckpoint: string | null;
  rollbackVariant: string | null;
  rollbackConfig?: PerModelConfig;
  rollbackLoadId: string | null;
  rollbackNativePathToken: string | null;
  rollbackNativePathExpiresAtMs: number | null;
  rollbackLoadedState: ReturnType<typeof useChatRuntimeStore.getState>;
  residentModelUnloaded: boolean;
  downloadKeepsResident: boolean;
  forceCancelActive: boolean;
  settledPromise: Promise<void>;
  markSettled: () => void;
};

let modelSelectionIntentEpoch = 0;
/** Bumped when a load ends without loading, since selectModel resolves quietly. */
let modelLoadCancelEpoch = 0;
let pendingExternalReplacement:
  | { intentId: number; config?: PerModelConfig }
  | null = null;
export type SelectedModelInput = {
  id: string;
  loadId?: string | null;
  isLora?: boolean;
  ggufVariant?: string;
  source?: string;
  isHubRepo?: boolean;
  loadingDescription?: string;
  isDownloaded?: boolean;
  expectedBytes?: number;
  downloadPresentation?: {
    label: string;
    filename: string;
    expectedBytes: number;
  };
  forceReload?: boolean;
  nativePathToken?: string;
  nativePathExpiresAtMs?: number | null;
  isGguf?: boolean;
  /** Undefined means unknown, not text-only. */
  isVision?: boolean;
  isDiffusion?: boolean;
  throwOnError?: boolean;
  keepSpeculative?: boolean;
  /** Only adopt an already-served model matching this pick; never /load. */
  adoptOnly?: boolean;
  pickedInChat?: boolean;
  stillWanted?: () => boolean;
  config?: PerModelConfig;
  loadConfig?: () => Promise<PerModelConfig | null>;
  previousConfig?: PerModelConfig;
};

async function readReloadHint(
  read: () => Promise<{ reloadRequired: boolean } | null>,
): Promise<ReloadHint> {
  try {
    return (await read()) ?? "unsupported";
  } catch (error) {
    return isSettingsRouteAbsent(error) ? "unsupported" : "unknown";
  }
}

async function readServerWideReloadHints(): Promise<boolean> {
  const [modelMemory, vramBudget] = await Promise.all([
    // Forced: an earlier read would reflect the replaced policy.
    readReloadHint(() => loadModelMemorySettings({ force: true })),
    // Rethrow, or a failed read and an absent route both give null.
    readReloadHint(() =>
      loadVramBudgetSettings({ force: true, rethrow: true }),
    ),
  ]);
  return serverWideReloadRequired({ modelMemory, vramBudget });
}

/** Order matters: position decides which card gets the model first. */
function sameGpuSelection(
  left: readonly number[] | null | undefined,
  right: readonly number[] | null | undefined,
): boolean {
  const a = left ?? [];
  const b = right ?? [];
  return a.length === b.length && a.every((id, index) => id === b[index]);
}

/** Call before clearCheckpoint, or it persists the cancelled target's config. */
function restoreRollbackConfigForClear(run: ActiveModelLoadRun): void {
  if (!run.rollbackConfig) return;
  applyPerModelConfigToRuntime(run.rollbackConfig, {
    isDiffusion: useChatRuntimeStore.getState().loadedIsDiffusion,
  });
}

const approvedRemoteCodeFingerprints = new Map<string, string>();
const fileAccessByLoad = new Map<
  string,
  { activeNativePathToken: string; activeNativePathExpiresAtMs: number | null }
>();
const NO_FILE_ACCESS = { activeNativePathToken: null, activeNativePathExpiresAtMs: null };
function rememberFileAccess(
  loadId: string | null | undefined,
  token: string | null | undefined,
  expiresAtMs: number | null | undefined,
): void {
  if (!(loadId && token)) return;
  fileAccessByLoad.set(loadId, {
    activeNativePathToken: token,
    activeNativePathExpiresAtMs: expiresAtMs ?? null,
  });
}
type PendingReplacementRollback = {
  checkpoint: string | null;
  config?: PerModelConfig;
  residentUnloaded?: boolean;
  variant?: string | null;
  loadId?: string | null;
  nativePathToken?: string | null;
  nativePathExpiresAtMs?: number | null;
  loadedState?: ReturnType<typeof useChatRuntimeStore.getState>;
};

let pendingReplacementRollback: PendingReplacementRollback | null = null;

const PREFLIGHT_LEASE_RETRY_MS = 250;
function rememberApprovedRemoteCode(
  checkpoint: string,
  fingerprint: string | null,
): void {
  if (fingerprint) approvedRemoteCodeFingerprints.set(checkpoint, fingerprint);
}

const MODEL_LOAD_TOAST_CLASSNAMES = {
  toast: "chat-model-load-toast",
  content: "gap-0.5 flex-1 min-w-0",
  title: "leading-5",
  description: "mt-0 w-full",
} as const;

const LORA_SUFFIX_RE = /_(\d{9,})$/;

const CLI_LOAD_POLL_IDLE_MS = 60_000;
const CLI_LOAD_POLL_MAX_MS = 600_000;
const CLI_LOAD_POLL_FAST_MS = 5_000;
const CLI_LOAD_POLL_FAST_INTERVAL_MS = 500;
const CLI_LOAD_POLL_IDLE_INTERVAL_MS = 2_000;

async function waitForServerModel(signal?: AbortSignal): Promise<void> {
  const started = Date.now();
  let sawLoad = false;

  while (
    !signal?.aborted &&
    !useChatRuntimeStore.getState().params.checkpoint &&
    !useChatRuntimeStore.getState().modelLoading
  ) {
    let status: InferenceStatusResponse | null = null;
    // Capped, or a half-open read parks the loop past the abort.
    const poll = statusPollSignal(signal);
    try {
      status = await getInferenceStatus(poll.signal);
    } catch {
      // A later poll can recover from a transient status failure.
    } finally {
      poll.dispose();
    }
    if (
      signal?.aborted ||
      useChatRuntimeStore.getState().params.checkpoint ||
      useChatRuntimeStore.getState().modelLoading
    ) {
      return;
    }

    if (status) {
      const loading = (status.loading?.length ?? 0) > 0;
      sawLoad ||= loading;
      if (!loading && status.active_model) {
        await tryAdoptServerActiveModel({ status });
        return;
      }
      if (!loading && sawLoad) return;
    }
    const elapsed = Date.now() - started;
    if (!sawLoad && elapsed >= CLI_LOAD_POLL_IDLE_MS) return;
    if (elapsed >= CLI_LOAD_POLL_MAX_MS) return;
    await new Promise((resolve) =>
      setTimeout(
        resolve,
        sawLoad || elapsed < CLI_LOAD_POLL_FAST_MS
          ? CLI_LOAD_POLL_FAST_INTERVAL_MS
          : CLI_LOAD_POLL_IDLE_INTERVAL_MS,
      ),
    );
  }
}

function parseTrailingEpoch(input: string): number | undefined {
  const match = input.match(LORA_SUFFIX_RE);
  if (!match) {
    return undefined;
  }
  const parsed = Number.parseInt(match[1], 10);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function stripTrailingEpoch(input: string): string {
  const cleaned = input.replace(LORA_SUFFIX_RE, "").replace(/[_-]+$/, "").trim();
  return cleaned || input;
}

function shortModelLabel(idOrName: string): string {
  const slash = idOrName.lastIndexOf("/");
  const label = slash >= 0 ? idOrName.slice(slash + 1) : idOrName;
  return label || idOrName;
}

function describeModel(model: {
  is_lora?: boolean;
  is_vision?: boolean;
  is_gguf?: boolean;
  is_mlx?: boolean;
  is_audio?: boolean;
  has_audio_input?: boolean;
  has_video_input?: boolean;
}): string | undefined {
  const tags: string[] = [];
  if (model.is_gguf) tags.push("GGUF");
  if (model.is_mlx) tags.push("MLX");
  if (model.is_lora) tags.push("LoRA");
  if (model.is_vision) tags.push("Vision");
  if (model.is_audio) tags.push("Audio");
  if (model.has_audio_input) tags.push("Audio Input");
  if (
    !model.is_lora &&
    !model.is_vision &&
    !model.is_gguf &&
    !model.is_mlx &&
    !model.is_audio &&
    !model.has_audio_input
  )
    tags.push("Base");
  return tags.join(" · ");
}

function toChatModelRow(model: {
  id: string;
  name?: string | null;
  is_lora?: boolean;
  is_vision?: boolean;
  is_gguf?: boolean;
  is_mlx?: boolean;
  is_audio?: boolean;
  audio_type?: string | null;
  has_audio_input?: boolean;
  has_video_input?: boolean;
}): ChatModelRow {
  return {
    id: model.id,
    name: model.name || model.id,
    description: describeModel(model),
    isLora: Boolean(model.is_lora),
    isVision: Boolean(model.is_vision),
    isGguf: Boolean(model.is_gguf),
    isMlx: Boolean(model.is_mlx),
    isAudio: Boolean(model.is_audio),
    audioType: model.audio_type ?? null,
    hasAudioInput: Boolean(model.has_audio_input),
    hasVideoInput: Boolean(model.has_video_input),
  };
}

export function syncModelCapabilities(
  modelId: string,
  resp: {
    display_name?: string | null;
    is_vision?: boolean;
    is_lora?: boolean;
    is_gguf?: boolean;
    is_mlx?: boolean;
    is_audio?: boolean;
    audio_type?: string | null;
    has_audio_input?: boolean;
    has_video_input?: boolean;
    speaks?: boolean;
    chat_audio?: boolean;
  },
): void {
  const store = useChatRuntimeStore.getState();
  const models = store.models;
  const synced = {
    isVision: Boolean(resp.is_vision),
    isGguf: Boolean(resp.is_gguf),
    isMlx: Boolean(resp.is_mlx),
    isAudio: Boolean(resp.is_audio),
    audioType: resp.audio_type ?? null,
    hasAudioInput: Boolean(resp.has_audio_input),
    hasVideoInput: Boolean(resp.has_video_input),

    speaks: Boolean(resp.speaks),
    chatAudio: Boolean(resp.chat_audio),
  };
  const idx = models.findIndex((m) => m.id === modelId);
  if (idx === -1) {
    store.setModels([
      ...models,
      {
        id: modelId,
        name:
          npuDisplayNameNow(modelId) ??
          modelDisplayName(resp.display_name || modelId),
        isLora: Boolean(resp.is_lora),
        ...synced,
      },
    ]);
  } else {
    const next = [...models];
    next[idx] = { ...next[idx], ...synced };
    store.setModels(next);
  }
}

function toLoraSummary(lora: {
  display_name: string;
  adapter_path: string;
  base_model?: string | null;
  source?: "training" | "exported" | null;
  export_type?: "lora" | "merged" | "gguf" | null;
  size_bytes?: number | null;
  audio_type?: string | null;
  gguf_base?: string | null;
  gguf_adapter?: string | null;
}): ChatLoraSummary {
  const idTail = lora.adapter_path.split("/").filter(Boolean).at(-1) ?? "";
  const updatedAt =
    parseTrailingEpoch(lora.display_name) ?? parseTrailingEpoch(idTail);

  return {
    id: lora.adapter_path,
    name: stripTrailingEpoch(lora.display_name),
    baseModel: lora.base_model || "Unknown base model",
    updatedAt,
    source: lora.source ?? undefined,
    exportType: lora.export_type ?? undefined,
    sizeBytes: lora.size_bytes ?? null,
    audioType: lora.audio_type ?? null,
    ggufBase: lora.gguf_base ?? null,
    ggufAdapter: lora.gguf_adapter ?? null,
  };
}

function getTrustRemoteCodeRequiredMessage(modelName: string): string {
  return `${modelName} was not loaded because its custom code was not approved. Load it again to review the code and approve it.`;
}

function getTransformersUpgradeRequiredMessage(modelName: string): string {
  return `${modelName} was not loaded because it needs a newer transformers release that was not installed. Load it again to install it.`;
}

let syncGeneration = 0;
let loraSyncGeneration = 0;
let lastIdleUnloadArmed = false;

export async function readIdleUnloadArmed(): Promise<boolean> {
  try {
    const settings = await loadOpenAIAutoSwitchSettings();
    lastIdleUnloadArmed = settings.idleUnloadActive;
  } catch {
    // Keep the last answer: a blip read as disarmed would discard the pick.
  }
  return lastIdleUnloadArmed;
}

function servedSelection(): string {
  const { loadedModels, params, activeGgufVariant } = useChatRuntimeStore.getState();
  return servedCheckpoint(loadedModels, params.checkpoint, activeGgufVariant);
}

// A lookup started before a newer status must not write the replaced quant.
let quantLookupGeneration = 0;

function publishLoadedModels(
  ids: string[],
  statusId?: string | null,
  statusQuant?: string | null,
  checkpoints?: string[],
  quants?: (string | null)[],
): void {
  const current = useChatRuntimeStore.getState().loadedModels;
  const known = new Map(current.map((m) => [m.checkpoint ?? m.id, m]));
  const next = ids.map((id, i) => {
    const checkpoint = checkpoints?.[i] || id;
    const prev = known.get(checkpoint);
    const quant =
      quants?.[i] ?? (id === statusId ? (statusQuant ?? null) : prev?.quant);
    return prev && prev.id === id && prev.quant === quant && prev.checkpoint === checkpoint
      ? prev
      : { id, quant, checkpoint };
  });
  if (next.length !== current.length || next.some((m, i) => m !== current[i])) {
    useChatRuntimeStore.setState({ loadedModels: next });
  }
  if (next.every((m) => m.quant !== undefined)) return;
  const lookup = ++quantLookupGeneration;
  void listOpenAIModels().then(
    (models) => {
      if (lookup !== quantLookupGeneration) return;
      const details = new Map(models.filter((m) => m.loaded).map((m) => [m.id, m]));
      const { loadedModels } = useChatRuntimeStore.getState();
      if (!loadedModels.some((m) => m.quant === undefined && details.has(m.id))) return;
      useChatRuntimeStore.setState({
        loadedModels: loadedModels.map((m) =>
          m.quant !== undefined || !details.has(m.id)
            ? m
            : { ...m, quant: details.get(m.id)?.quant ?? null },
        ),
      });
    },
    () => {},
  );
}

function stopQueuedRuns(decision: StopRunningChatsDecision, scoped: boolean): void {
  if (scoped) {
    requestScopedLocalPromptQueueStop(decision.promptQueueThreadIds);
    return;
  }
  cancelPreStreamRunReservations(decision.preStreamRunTokens);
  requestLocalPromptQueueStop(decision.promptQueueThreadIds);
}

function unloadKeptModel(keptId: string): Promise<boolean> {
  return confirmStopRunningChatsIfNeeded("Unloading this model", "unload", keptId).then(
    async (decision) => {
      if (!decision.proceed) return false;
      stopQueuedRuns(decision, true);
      const { loadedModels, newChatModel } = useChatRuntimeStore.getState();
      await unloadModel({ model_path: keptId, force_cancel_active: decision.forceCancelActive });
      forgetNewChatModel(
        (modelId) => servedCheckpoint(loadedModels, modelId, newChatModel.ggufVariant) === keptId,
      );
      return true;
    },
  );
}

export async function syncInferenceStatusToStore(options?: {
  signal?: AbortSignal;
  account?: ModelPickAccount;
  adopting?: string;
  includeLoras?: boolean;
  preserveIdleUnloaded?: boolean;
  externalChatSlotLoad?: boolean;
  quiet?: boolean;
  previous?: { checkpoint: string; ggufVariant: string | null };
}): Promise<void> {
  const signal = options?.signal;
  const downWhenIssued = isBackendDownForDesktopUpdate();
  const includeLoras = options?.includeLoras ?? true;
  const generation = ++syncGeneration;
  const loraGeneration = includeLoras ? ++loraSyncGeneration : null;
  const superseded = () => generation !== syncGeneration || options?.account?.active() === false;
  const loraSuperseded = () =>
    (loraGeneration !== null && loraGeneration !== loraSyncGeneration) || options?.account?.active() === false;
  const { setModels, setLoras, setCheckpoint, setModelsError } =
    useChatRuntimeStore.getState();
  setModelsError(null);
  try {
    const selectedAtStart = useChatRuntimeStore.getState().params.checkpoint;
    const variantAtStart = useChatRuntimeStore.getState().activeGgufVariant;
    const [listRes, statusRes, , idleUnloadArmed] = await Promise.all([
      listModels(),
      getInferenceStatus(signal, options?.adopting ?? servedSelection(), options?.account?.request),
      includeLoras
        ? listLoras().then(
            (lorasRes) => {
              if (!signal?.aborted && !loraSuperseded()) {
                setLoras(
                  lorasRes.loras
                    .filter((lora) => !lora.is_decision && !lora.is_embedding)
                    .map(toLoraSummary),
                );
              }
              return lorasRes;
            },
            (error) => {
              if (!signal?.aborted && !loraSuperseded()) {
                useChatRuntimeStore.setState({ loraInventorySettled: true });
              }
              throw error;
            },
          )
        : Promise.resolve(null),
      options?.preserveIdleUnloaded
        ? readIdleUnloadArmed()
        : Promise.resolve(false),
    ]);

    if (signal?.aborted || superseded()) return;

    syncKeepModelsLoaded(statusRes.multi_model_mode);
    setModels(listRes.models.map(toChatModelRow));
    const loadedBefore = useChatRuntimeStore.getState().loadedModels;
    publishLoadedModels(
      statusRes.serving ?? [],
      statusRes.active_model,
      statusRes.gguf_variant,
      statusRes.serving_checkpoints,
      statusRes.serving_quants,
    );
    const recovering = useChatRuntimeStore.getState();
    if (
      recovering.residentCheckpoint &&
      statusRes.loading?.includes(loadingModelId(recovering.residentCheckpoint))
    ) {
      const kept = keepRecoveringCopies(
        loadedBefore,
        recovering.loadedModels,
        recovering.residentCheckpoint,
        recovering.activeGgufVariant,
      );
      if (kept !== recovering.loadedModels)
        useChatRuntimeStore.setState({ loadedModels: [...kept] });
    }

    const statusLoading = (statusRes.loading?.length ?? 0) > 0;
    // Adopting the outgoing model sets the checkpoint the observer needs empty.
    if (statusLoading && serverModelWaitOutstanding()) return;

    const selectedCheckpoint = useChatRuntimeStore.getState().params.checkpoint;
    const isExternalSelectionActive = isExternalModelId(selectedCheckpoint);
    const variantNow = useChatRuntimeStore.getState().activeGgufVariant;
    const selectionChanged =
      selectedCheckpoint !== selectedAtStart ||
      (variantNow ?? null) !== (variantAtStart ?? null);
    // Treat a TTS or Translate slot as empty so the stale chat pick is evicted.
    const chatActiveModel =
      statusRes.active_model &&
      !isSpeechOnlyStatus(statusRes) &&
      !isTranslationHeldSlot(statusRes.active_model, selectedCheckpoint) &&
      !(statusLoading && options?.externalChatSlotLoad);
    // A character's load displaced the chat's model: keep the pick.
    if (
      isDisplacedChatSelection(selectedCheckpoint, variantNow) &&
      selectedCheckpoint &&
      !isExternalSelectionActive &&
      !selectionChanged &&
      (resolveInferenceCheckpointId(statusRes) !== selectedCheckpoint ||
        (statusRes.gguf_variant ?? null) !== (variantNow ?? null))
    ) {
      useChatRuntimeStore.setState({ residentCheckpoint: null });
      return;
    }
    if (
      chatActiveModel &&
      !isExternalSelectionActive &&
      !selectionChanged
    ) {
      const checkpointId = resolveInferenceCheckpointId(statusRes);
      if (checkpointId) {
        const previousGgufVariant =
          useChatRuntimeStore.getState().activeGgufVariant;
        if (
          checkpointId !== selectedCheckpoint ||
          (statusRes.gguf_variant ?? null) !== (previousGgufVariant ?? null)
        ) {
          useChatRuntimeStore.setState({ activeLoadId: null });
        }
        const file = fileAccessByLoad.get(statusRes.native_load_id ?? "");
        // An unknown load under the same name is the same file, loaded by another window.
        if (file || checkpointId !== selectedCheckpoint) {
          useChatRuntimeStore.setState(file ?? NO_FILE_ACCESS);
        }
        setCheckpoint(checkpointId, statusRes.gguf_variant);
        applyActiveModelStatusToStore(statusRes, {
          previousCheckpoint: options?.previous?.checkpoint ?? selectedCheckpoint,
          previousGgufVariant: options?.previous ? options.previous.ggufVariant : previousGgufVariant,
          adoptingExistingServerModel: selectedCheckpoint === "",
        });
        syncModelCapabilities(checkpointId, statusRes);

        // History can load before this status sets a window, so recount.
        const hydrated = useChatRuntimeStore.getState();
        if (
          (hydrated.contextUsage == null || hydrated.contextUsage.estimated) &&
          hydrated.activeThreadId != null &&
          hydrated.loadedContextLength != null &&
          !isExternalModelId(checkpointId)
        ) {
          void refreshContextUsage({ threadId: hydrated.activeThreadId });
        }
      }
    } else if (
      !chatActiveModel &&
      !isExternalSelectionActive &&
      !selectionChanged
    ) {
      if (isIdleUnloadedStatus(statusRes, idleUnloadArmed)) return;
      const { residentCheckpoint: wasResident, modelLoading } =
        useChatRuntimeStore.getState();
      if (
        wasResident &&
        statusRes.loading?.includes(loadingModelId(wasResident))
      )
        return;
      // specFallbackReason survives; clearing only activeModelIsLocal mislabels the warning.
      useChatRuntimeStore.setState({
        residentCheckpoint: null,
        modelRequiresTrustRemoteCode: false,
        loadedIsMultimodal: false,
        loadedVisionDisabledByUser: null,
        loadedVisionNeedsGpu: false,
        loadedIsDiffusion: false,
      });
      if (
        (wasResident || options?.previous || isSpeechOnlyStatus(statusRes)) &&
        selectedCheckpoint &&
        (!modelLoading || options?.externalChatSlotLoad)
      ) {
        if (wasResident) {
          toast.info(`${wasResident} is no longer loaded`, {
            description:
              "The server released it, as loading an image, video or audio model does, or its process stopped. Pick it again to keep chatting.",
          });
        }
        useChatRuntimeStore.getState().clearCheckpoint();
      }
    }
  } catch (error) {
    if (signal?.aborted || superseded()) return;
    if (options?.quiet) return;
    if (isSilencedDesktopUpdateFailure(error, downWhenIssued)) return;
    const message =
      error instanceof Error ? error.message : "Failed to load models";
    setModelsError(message);
    toast.error("Failed to refresh models", {
      description: message,
    });
  }
}

async function refreshAndWaitForServerModel(options?: {
  signal?: AbortSignal;
  includeLoras?: boolean;
  preserveIdleUnloaded?: boolean;
  externalChatSlotLoad?: boolean;
}): Promise<void> {
  const signal = options?.signal;
  const release = beginServerModelWait(signal);
  try {
    await syncInferenceStatusToStore(options);
    await waitForServerModel(signal);
  } finally {
    release();
  }
}

/**
 * Reconcile the UI after the SERVER unloaded the active local model (e.g. llama.cpp update).
 */
export async function resyncInferenceStatusAfterServerModelChange(): Promise<void> {
  invalidateLlamaFlagCatalog();
  if (!isExternalModelId(useChatRuntimeStore.getState().params.checkpoint)) {
    useChatRuntimeStore.getState().clearCheckpoint();
  }
  await syncInferenceStatusToStore();
  // The update also unloads audio.cpp models; without these, Audio's Generate stays enabled and 400s.
  notifyModelLifecycle({ runtime: "chat", loading: false, model: null });
  notifyModelLifecycle({ runtime: "stt", loading: false, model: null });
}

export async function resyncInferenceStatusAfterKeptModelsUnload(): Promise<void> {
  for (let attempt = 0; attempt < 15; attempt++) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    const status = await getInferenceStatus().catch(() => null);
    if (!status || (status.serving?.length ?? 0) <= 1) break;
  }
  await syncInferenceStatusToStore({ includeLoras: false, quiet: true });
  notifyModelLifecycle({ runtime: "chat", loading: false, model: null });
}

function pickOf(info: {
  id: string;
  ggufVariant?: string | null;
  nativePathToken?: string | null;
}): LoadingModelPick {
  return {
    id: info.id,
    ggufVariant: info.ggufVariant ?? null,
    nativePathToken: info.nativePathToken ?? null,
  };
}

function endModelPick(model: { id: string; displayName: string; ggufVariant?: string | null; nativePathToken?: string | null }): void {
  const { params, clearLoadingModelPick } = useChatRuntimeStore.getState();
  clearLoadingModelPick(pickOf(model));
  if (useChatRuntimeStore.getState().params !== params) {
    toast.info(translate("chatComposer.toast.changesKept", { model: shortModelLabel(model.displayName) }));
  }
}

function pickerCalls(account?: ModelPickAccount) {
  return modelPickRequests({
    getInferenceStatus, fetchGgufStagedMetadata, validateModel, loadModel, unloadModel,
    getGgufDownloadProgress, getDownloadProgress, getLoadProgress, prepareHfTokenForUse,
    confirmGgufReview, confirmStopRunningChatsIfNeeded,
  }, account);
}

export function useChatModelRuntime(account?: ModelPickAccount) {
  const checkpoint = useChatRuntimeStore((state) => state.params.checkpoint);
  const models = useChatRuntimeStore((state) => state.models);
  const loras = useChatRuntimeStore((state) => state.loras);
  const setParams = useChatRuntimeStore((state) => state.setParams);
  const setModelsError = useChatRuntimeStore((state) => state.setModelsError);
  const setLastModelLoadError = useChatRuntimeStore(
    (state) => state.setLastModelLoadError,
  );
  const setFailedModelLoad = useChatRuntimeStore(
    (state) => state.setFailedModelLoad,
  );
  const clearCheckpoint = useChatRuntimeStore((state) => state.clearCheckpoint);

  useEffect(() => {
    let cancelled = false;
    loadMultiModelEnabled("Failed to read the multiple models setting").then(
      (enabled) => {
        if (!cancelled && (!account || account.active())) {
          useChatRuntimeStore.getState().setKeepModelsLoaded(enabled);
        }
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, [account]);

  const [loadingModel, setLoadingModel] = useState<{
    id: string;
    displayName: string;
    isDownloaded?: boolean;
    isCachedLora?: boolean;
    ggufVariant?: string | null;
    nativePathToken?: string | null;
  } | null>(null);
  const [loadToastDismissed, setLoadToastDismissed] = useState(false);
  const [loadProgress, setLoadProgress] = useState<{
    percent: number | null;
    label: string | null;
    phase: "downloading" | "starting";
  } | null>(null);
  const loadAbortRef = useRef<AbortController | null>(null);
  const loadingModelRef = useRef<typeof loadingModel>(null);
  const loadToastIdRef = useRef<string | number | null>(null);
  const loadToastDismissedRef = useRef(false);
  const cancelUnloadPendingRef = useRef(false);
  const loadLifecycleLeaseRef = useRef<ModelLifecycleLease | null>(null);
  const activeLoadRunRef = useRef<ActiveModelLoadRun | null>(null);

  const setLoadToastDismissedState = useCallback((dismissed: boolean) => {
    loadToastDismissedRef.current = dismissed;
    setLoadToastDismissed(dismissed);
  }, []);

  const resetLoadingUi = useCallback(() => {
    const inFlight = loadingModelRef.current;
    setLoadingModel(null);
    setLoadProgress(null);
    loadingModelRef.current = null;
    loadAbortRef.current = null;
    loadToastIdRef.current = null;
    setLoadToastDismissedState(false);
    if (inFlight) {
      endModelPick(inFlight);
    }
    if (!cancelUnloadPendingRef.current) {
      const lease = loadLifecycleLeaseRef.current;
      loadLifecycleLeaseRef.current = null;
      if (lease !== null) {
        useChatRuntimeStore.getState().endModelLoading(lease);
      }
    }
  }, [setLoadToastDismissedState]);

  const resetLoadingUiForRun = useCallback(
    (run: ActiveModelLoadRun) => {
      if (!ownsModelLoadRun(activeLoadRunRef.current, run)) return;
      // Cancellation owns the slot until /unload settles.
      if (run.cancelPromise) return;
      activeLoadRunRef.current = releaseOwnedModelLoadRun(
        activeLoadRunRef.current,
        run,
      );
      resetLoadingUi();
    },
    [resetLoadingUi],
  );

  const renderLoadDescription = useCallback(
    (
      title: string,
      message: string,
      progressPercent?: number | null,
      progressLabel?: string | null,
    ) =>
      createElement(ModelLoadDescription, {
        title,
        message,
        progressPercent,
        progressLabel,
      }),
    [],
  );

  const refresh = useCallback(
    async (options?: {
      waitForServerModel?: boolean;
      signal?: AbortSignal;
      adopting?: string;
      includeLoras?: boolean;
      preserveIdleUnloaded?: boolean;
      externalChatSlotLoad?: boolean;
      previous?: { checkpoint: string; ggufVariant: string | null };
    }) => {
      if (account && !account.active()) return;
      if (options?.waitForServerModel) {
        await refreshAndWaitForServerModel(options);
        return;
      }
      await syncInferenceStatusToStore(account ? { ...options, account } : options);
    },
    [account],
  );

  useEffect(
    () =>
      subscribeModelLifecycle(({ runtime }) => {
        // STT evicts nothing; TTS takes this very slot.
        if (runtime === "chat" || runtime === "stt") return;
        // Both edges: chat is evicted inside the load POST, before the download starts.
        void refresh({
          includeLoras: false,
          externalChatSlotLoad: runtime === "tts",
        });
      }),
    [refresh],
  );

  useEffect(
    () =>
      subscribeResidentStatusRefresh(() => {
        void refresh({ includeLoras: false, preserveIdleUnloaded: true });
      }),
    [refresh],
  );

  /** The abort signal cannot stop an in-flight POST, so await /unload. */
  const cancelLoadRun = useCallback(
    async (
      expectedRun?: ActiveModelLoadRun,
      preserveCheckpoint = false,
    ): Promise<boolean> => {
      const { unloadModel, getInferenceStatus } = pickerCalls(account);
      if (account && !account.active()) return false;
      const run = activeLoadRunRef.current;
      if (!run || (expectedRun && !ownsModelLoadRun(run, expectedRun))) {
        return false;
      }
      if (run.cancelPromise) return run.cancelPromise;

      const model = loadingModelRef.current;
      modelLoadCancelEpoch += 1;
      run.abortController.abort();
      loadAbortRef.current = null;
      loadingModelRef.current = null;
      const tid = loadToastIdRef.current;
      loadToastIdRef.current = null;
      setLoadingModel(null);
      setLoadProgress(null);
      setLoadToastDismissedState(false);
      if (tid != null) toast.dismiss(tid);
      if (model) {
        endModelPick(model);
      }
      const isCachedOrLocal = model?.isDownloaded || model?.isCachedLora;
      toast.info("Stopping model load", {
        description: isCachedOrLocal
          ? undefined
          : "The current download may still finish in the background.",
      });
      const cancelPromise = (async (): Promise<boolean> => {
        try {
          // Unforced: a chat may stream on the previous model.
          if (run.loadAttemptPath) {
            await unloadModel({
              model_path: run.loadAttemptPath,
              cancel_load_request_id: run.requestId,
            });
          }
          if (!preserveCheckpoint && (!account || account.active())) {
            if (!useChatRuntimeStore.getState().keepModelsLoaded || run.residentModelUnloaded) {
              clearCheckpoint();
            }
            await refresh();
          }
          return true;
        } catch (error) {
          if (account && !account.active()) return false;
          const detail =
            error instanceof Error ? error.message : "Unknown unload error";
          const message = `Failed to stop ${model?.displayName ?? "the model"}`;
          setModelsError(`${message}: ${detail}`);
          toast.error(message, { description: detail });
          // The request failed, so reconcile against the backend before releasing the slot.
          try {
            // The unabortable /load can still land: read status after the run stops.
            await run.settledPromise;
            await refresh();
            if (account && !account.active()) return false;
            setModelsError(`${message}: ${detail}`);
          } catch (refreshError) {
            const refreshDetail =
              refreshError instanceof Error
                ? refreshError.message
                : "Unknown status refresh error";
            setModelsError(
              `${message}: ${detail}. Failed to refresh model status: ${refreshDetail}`,
            );
          }
          return false;
        } finally {
          if (ownsModelLoadRun(activeLoadRunRef.current, run)) {
            await run.settledPromise;
            if (
              run.loadAttemptPath &&
              (run.forceCancelActive || run.downloadKeepsResident) &&
              !run.residentModelUnloaded
            ) {
              try {
                const status = await getInferenceStatus(undefined, run.rollbackCheckpoint ?? undefined);
                if ((status.loading?.length ?? 0) === 0) {
                  run.residentModelUnloaded = !residentModelMatchesPick(status, {
                    id: run.rollbackCheckpoint ?? "",
                    loadPath: run.rollbackLoadId ?? run.rollbackCheckpoint,
                    ggufVariant: run.rollbackVariant,
                  });
                }
              } catch {
                // Unavailable status is inconclusive: keep the checkpoint.
              }
            }
            if (
              (!run.loadAttemptPath && run.residentModelUnloaded) ||
              (run.loadAttemptPath &&
                (run.forceCancelActive || run.downloadKeepsResident) &&
                run.residentModelUnloaded)
            ) {
              try {
                if (account && !account.active()) throw new Error("Model selection account changed.");
                restoreRollbackConfigForClear(run);
                clearCheckpoint();
                await refresh();
              } catch {
                // The cancel's own error reporting stands; the slot is still released.
              }
            }
            activeLoadRunRef.current = releaseOwnedModelLoadRun(
              activeLoadRunRef.current,
              run,
            );
            const lease = loadLifecycleLeaseRef.current;
            loadLifecycleLeaseRef.current = null;
            if (lease !== null) {
              useChatRuntimeStore.getState().endModelLoading(lease);
            }
          }
        }
      })();
      run.cancelPromise = cancelPromise;
      return cancelPromise;
    },
    [account, clearCheckpoint, refresh, setLoadToastDismissedState, setModelsError],
  );

  const cancelLoadingWithCheckpointPolicy = useCallback(
    (preserveCheckpoint = false): Promise<boolean> => {
      const run = activeLoadRunRef.current;
      if (run) return cancelLoadRun(run, preserveCheckpoint);
      if (loadingModelRef.current) {
        const tid = loadToastIdRef.current;
        resetLoadingUi();
        if (tid != null) toast.dismiss(tid);
      }
      return Promise.resolve(false);
    },
    [cancelLoadRun, resetLoadingUi],
  );

  const cancelLoading = useCallback(
    (): Promise<boolean> => cancelLoadingWithCheckpointPolicy(false),
    [cancelLoadingWithCheckpointPolicy],
  );
  const cancelLoadingForReplacement = useCallback(
    async (intentId: number): Promise<boolean> => {
      const run = activeLoadRunRef.current;
      pendingExternalReplacement = { intentId, config: run?.rollbackConfig };
      const stopped = await cancelLoadingWithCheckpointPolicy(true);
      if (!stopped && !activeLoadRunRef.current) {
        return true;
      }
      if (!stopped && pendingExternalReplacement?.intentId === intentId) {
        pendingExternalReplacement = null;
      }
      return stopped;
    },
    [cancelLoadingWithCheckpointPolicy],
  );

  const invalidatePendingModelSelection = useCallback((): number => {
    modelSelectionIntentEpoch += 1;
    endLocalPick();
    return modelSelectionIntentEpoch;
  }, []);

  const discardExternalReplacement = useCallback((intentId: number): void => {
    if (pendingExternalReplacement?.intentId === intentId) {
      pendingExternalReplacement = null;
      pendingReplacementRollback = null;
    }
  }, []);

  const restoreConfigForExternalReplacement = useCallback(
    (intentId: number): void => {
      const config =
        (pendingExternalReplacement?.intentId === intentId
          ? pendingExternalReplacement.config
          : undefined) ?? pendingReplacementRollback?.config;
      if (config) {
        applyPerModelConfigToRuntime(config, {
          isDiffusion: useChatRuntimeStore.getState().loadedIsDiffusion,
        });
      }
      discardExternalReplacement(intentId);
      pendingReplacementRollback = null;
    },
    [discardExternalReplacement],
  );

  const isModelSelectionIntentCurrent = useCallback(
    (intentId: number) => modelSelectionIntentEpoch === intentId,
    [],
  );

  const readModelLoadEpochs = useCallback(
    () => ({ intent: modelSelectionIntentEpoch, cancels: modelLoadCancelEpoch }),
    [],
  );

  const selectModel = useCallback(
    async (selection: string | SelectedModelInput) => {
      const {
        getInferenceStatus, fetchGgufStagedMetadata, validateModel, loadModel, unloadModel,
        getGgufDownloadProgress, getDownloadProgress, getLoadProgress, prepareHfTokenForUse,
        confirmGgufReview, confirmStopRunningChatsIfNeeded,
      } = pickerCalls(account);
      const leftAccount = () => account?.active() === false;
      if (leftAccount()) return;
      const pickedInChat =
        (typeof selection === "string" ? undefined : selection.pickedInChat) ??
        useChatRuntimeStore.getState().chatOwnsModel;
      const modelId = typeof selection === "string" ? selection : selection.id;
      const loadPath =
        (typeof selection === "string" ? null : selection.loadId) || modelId;
      const ggufVariant =
        typeof selection === "string" ? undefined : selection.ggufVariant;
      let forceReload =
        typeof selection === "string" ? false : selection.forceReload ?? false;
      const nativePathToken =
        typeof selection === "string" ? undefined : selection.nativePathToken;
      const nativePathExpiresAtMs =
        typeof selection === "string"
          ? null
          : selection.nativePathExpiresAtMs ?? null;
      const explicitIsGguf =
        typeof selection === "string" ? undefined : selection.isGguf;
      let isDiffusion =
        typeof selection === "string" ? undefined : selection.isDiffusion;
      let previousConfigForReplacement =
        typeof selection === "string" ? undefined : selection.previousConfig;
      const restorePreviousConfig = () => {
        if (leftAccount()) return;
        if (previousConfigForReplacement) {
          applyPerModelConfigToRuntime(previousConfigForReplacement, {
            isDiffusion:
              useChatRuntimeStore.getState().loadedIsDiffusion,
          });
        }
      };
      const throwOnError =
        typeof selection === "string" ? false : selection.throwOnError ?? false;
      let keepSpeculative =
        typeof selection === "string" ? false : selection.keepSpeculative ?? false;
      const adoptOnly =
        typeof selection === "string" ? false : selection.adoptOnly ?? false;
      const stillWanted =
        (typeof selection === "string" ? undefined : selection.stillWanted) ??
        (() => true);
      // An automatic pick never displaces a load, even one still in preflight.
      const loadInFlight = () =>
        Boolean(
          activeLoadRunRef.current ||
            loadingModelRef.current ||
            useChatRuntimeStore.getState().loadingModelPick ||
            useChatRuntimeStore.getState().modelLoading,
        );
      const currentVariant = useChatRuntimeStore.getState().activeGgufVariant;
      const initiallyLoadingSamePick =
        loadingModelRef.current?.id === modelId &&
        (loadingModelRef.current?.ggufVariant ?? null) === (ggufVariant ?? null) &&
        (loadingModelRef.current?.nativePathToken ?? null) ===
          (nativePathToken ?? null);
      if (
        !forceReload &&
        (!modelId ||
          (checkpoint === modelId &&
            (ggufVariant ?? null) === (currentVariant ?? null) &&
            !loadingModelRef.current &&
            !useChatRuntimeStore.getState().loadingModelPick &&
            !pendingReplacementRollback))
      ) {
        if (modelId) modelSelectionIntentEpoch += 1;
        restorePreviousConfig();
        return;
      }
      if (
        initiallyLoadingSamePick &&
        !activeLoadRunRef.current?.cancelPromise
      ) {
        restorePreviousConfig();
        return;
      }
      if (adoptOnly && (loadInFlight() || !stillWanted())) {
        restorePreviousConfig();
        return;
      }
      dismissStartToastsForModelSelection();

      // Register intent before awaiting cancel, so stale cleanup can't clobber config.
      const loadIntentId = ++modelSelectionIntentEpoch;
      const activeRunBeforeCredentials = activeLoadRunRef.current;

      const isLocal = isLocalModelPath(modelId);
      let hfToken = useChatRuntimeStore.getState().hfToken || null;
      // Prompt for the Hub token before cancelling a run: a decline must not strand the resident it unloaded.
      const mayReachHub =
        !adoptOnly && !isLocal && !isOllamaModelId(modelId) && nativePathToken == null;
      if (mayReachHub) {
        const preparedToken = await prepareHfTokenForUse(hfToken);
        if (!preparedToken.proceed) {
          modelLoadCancelEpoch += 1;
          if (modelSelectionIntentEpoch === loadIntentId) {
            toast.error("Model load cancelled.");
            if (activeRunBeforeCredentials) {
              void activeRunBeforeCredentials.settledPromise.then(async () => {
                if (leftAccount()) return;
                if (modelSelectionIntentEpoch !== loadIntentId) return;
                if (!activeRunBeforeCredentials.residentModelUnloaded) {
                  const current = useChatRuntimeStore.getState();
                  if (
                    current.params.checkpoint ===
                    activeRunBeforeCredentials.rollbackCheckpoint
                  ) {
                    restoreRollbackConfigForClear(activeRunBeforeCredentials);
                  }
                  return;
                }
                if (activeRunBeforeCredentials.residentModelUnloaded) {
                  try {
                    const status = await getInferenceStatus(
                      undefined,
                      activeRunBeforeCredentials.rollbackCheckpoint ?? undefined,
                    );
                    if (modelSelectionIntentEpoch !== loadIntentId) return;
                    if (
                      (status.loading?.length ?? 0) === 0 &&
                      useChatRuntimeStore.getState().params.checkpoint ===
                        activeRunBeforeCredentials.rollbackCheckpoint
                    ) {
                      if (!status.active_model) {
                        restoreRollbackConfigForClear(activeRunBeforeCredentials);
                        useChatRuntimeStore.getState().clearCheckpoint();
                      } else if (
                        residentModelMatchesPick(status, {
                          id: activeRunBeforeCredentials.rollbackCheckpoint ?? "",
                          loadPath:
                            activeRunBeforeCredentials.rollbackLoadId ??
                            activeRunBeforeCredentials.rollbackCheckpoint,
                          ggufVariant: activeRunBeforeCredentials.rollbackVariant,
                        })
                      ) {
                        restoreRollbackConfigForClear(activeRunBeforeCredentials);
                      }
                      await refresh();
                    }
                  } catch {
                    // Preserve state when backend status is unavailable; a later refresh can reconcile it.
                  }
                  return;
                }
              });
            }
          }
          return;
        }
        hfToken = preparedToken.token;
      }
      if (typeof selection !== "string" && selection.loadConfig) {
        selection.config = (await selection.loadConfig()) ?? undefined;
        keepSpeculative = selection.config !== undefined;
      }
      if (modelSelectionIntentEpoch !== loadIntentId) return;
      if (leftAccount()) return;
      // A prior run may have failed while this pick was waiting for Hub credentials.
      if (activeRunBeforeCredentials && activeLoadRunRef.current !== activeRunBeforeCredentials) {
        const current = useChatRuntimeStore.getState();
        if (
          !activeRunBeforeCredentials.residentModelUnloaded &&
          !activeRunBeforeCredentials.loadAttemptPath &&
          current.params.checkpoint === activeRunBeforeCredentials.rollbackCheckpoint
        ) {
          if (activeRunBeforeCredentials.rollbackConfig) {
            previousConfigForReplacement = activeRunBeforeCredentials.rollbackConfig;
            restoreRollbackConfigForClear(activeRunBeforeCredentials);
          }
        } else if (
          activeRunBeforeCredentials.loadAttemptPath &&
          current.params.checkpoint != null
        ) {
          if (
            current.params.checkpoint !== activeRunBeforeCredentials.rollbackCheckpoint
          ) {
            previousConfigForReplacement = currentRuntimePerModelConfig({
              includeMaxSeqLength: true,
            });
          } else if (activeRunBeforeCredentials.residentModelUnloaded) {
            // A failed compensation reload leaves a checkpoint with nothing resident.
            try {
              const status = await getInferenceStatus(
                undefined,
                activeRunBeforeCredentials.rollbackCheckpoint ?? undefined,
              );
              if (
                (status.loading?.length ?? 0) === 0 &&
                residentModelMatchesPick(status, {
                  id: activeRunBeforeCredentials.rollbackCheckpoint ?? "",
                  loadPath:
                    activeRunBeforeCredentials.rollbackLoadId ??
                    activeRunBeforeCredentials.rollbackCheckpoint,
                  ggufVariant: activeRunBeforeCredentials.rollbackVariant,
                })
              ) {
                previousConfigForReplacement = currentRuntimePerModelConfig({
                  includeMaxSeqLength: true,
                });
              }
            } catch {
              // Keep the existing snapshot if backend status is unavailable.
            }
          }
        }
      }




      if (pendingReplacementRollback?.config) {
        previousConfigForReplacement = pendingReplacementRollback.config;
      }
      // The cancelled run's own rollback target was the last working model.
      const inheritCancelledRunRollback = (cancelledRun: ActiveModelLoadRun) => {
        if (cancelledRun.rollbackConfig) {
          previousConfigForReplacement = cancelledRun.rollbackConfig;
        }
        pendingReplacementRollback = {
          checkpoint: cancelledRun.rollbackCheckpoint,
          config: previousConfigForReplacement,
          residentUnloaded: cancelledRun.residentModelUnloaded,
          variant: cancelledRun.rollbackVariant ?? null,
          loadId: cancelledRun.rollbackLoadId,
          nativePathToken: cancelledRun.rollbackNativePathToken,
          nativePathExpiresAtMs: cancelledRun.rollbackNativePathExpiresAtMs,
          loadedState: cancelledRun.rollbackLoadedState,
        };
      };

      if (leftAccount()) return;
      // A different pick supersedes the load in flight.
      while (true) {
        const activeRun = activeLoadRunRef.current;
        const inFlightLoad =
          loadingModelRef.current ??
          useChatRuntimeStore.getState().loadingModelPick;
        if (adoptOnly && (inFlightLoad || activeRun)) {
          restorePreviousConfig();
          return;
        }
        // Break only when picker and run are both gone: the run holds the lease mid-cancel.
        if (!inFlightLoad && !activeRun) break;
        if (inFlightLoad) {
          const loadingSamePick =
            inFlightLoad.id === modelId &&
            (inFlightLoad.ggufVariant ?? null) === (ggufVariant ?? null) &&
            (inFlightLoad.nativePathToken ?? null) === (nativePathToken ?? null);
          if (loadingSamePick && !activeRun?.cancelPromise) {
            restorePreviousConfig();
            return;
          }
          if (!activeRun) {
            restorePreviousConfig();
            return;
          }
        }
        if (!activeRun) break;
        inheritCancelledRunRollback(activeRun);
        const stopped = await cancelLoadRun(activeRun, true);
        if (leftAccount()) return;
        // Cancellation can settle after release, so adopt the target again.
        inheritCancelledRunRollback(activeRun);
        if (modelSelectionIntentEpoch !== loadIntentId) {
          if (throwOnError) {
            throw new Error("Model selection was superseded by a newer choice.");
          }
          return;
        }
        if (!stopped) {
          restorePreviousConfig();
          pendingReplacementRollback = null;
          const message =
            "The current model could not be stopped, so the new model was not loaded.";
          setModelsError(message);
          if (throwOnError) throw new Error(message);
          return;
        }
      }

      // A local pick that is superseded by a later selection must not keep the slot.
      const rivalLoadStarted = (): boolean => {
        const rival = useChatRuntimeStore.getState().loadingModelPick;
        if (!rival) return false;
        return !(
          rival.id === modelId &&
          (rival.ggufVariant ?? null) === (ggufVariant ?? null) &&
          (rival.nativePathToken ?? null) === (nativePathToken ?? null)
        );
      };
      if (modelSelectionIntentEpoch !== loadIntentId) {
        if (throwOnError) {
          throw new Error("Model selection was superseded by a newer choice.");
        }
        return;
      }
      // Ask the backend: an external pick leaves the local model resident.
      const selectedCheckpoint =
        useChatRuntimeStore.getState().params.checkpoint;
      const pendingConfig =
        typeof selection !== "string" ? selection.config : undefined;
      const reopensNativeFile =
        nativePathToken != null &&
        selectedCheckpoint === modelId &&
        nativePathToken === useChatRuntimeStore.getState().activeNativePathToken;
      let budgetOnly: "running" | "idle" | null = null;
      // undefined = not asked (a dropped file), null = no answer.
      let pickStatus: InferenceStatusResponse | null | undefined;
      if (!nativePathToken || (forceReload && reopensNativeFile)) {
        // A quant loaded beside its repo's other quant answers only to its own name.
        const readPickStatus = () =>
          getInferenceStatus(
            undefined,
            servedCheckpoint(
              useChatRuntimeStore.getState().loadedModels,
              modelId,
              ggufVariant,
            ),
          ).catch(() => null);
        const residentStatus = await readPickStatus();
        if (leftAccount()) return;
        pickStatus = residentStatus;
        const pickedGpuIds = pendingConfig?.selectedGpuIds;
        if (residentStatus && pickedGpuIds !== undefined) {
          await ensureGpuDeviceCache().catch(() => {});
        }
        const live = useChatRuntimeStore.getState();
        const resetsPerModelSettings = Boolean(
          live.params.checkpoint &&
            (live.params.checkpoint !== modelId ||
              (live.activeGgufVariant ?? null) !== (ggufVariant ?? null)) &&
            !keepSpeculative,
        );
        const comparedConfig =
          pendingConfig ??
          (resetsPerModelSettings
            ? {
                ...DEFAULT_PER_MODEL_CONFIG,
                tensorParallel: live.tensorParallel ?? false,
              }
            : currentRuntimePerModelConfig());
        const managedFlags = residentStatus && (!adoptOnly || pickedGpuIds !== undefined)
          ? await loadManagedLlamaFlags().catch(() => null)
          : null;
        if (leftAccount()) return;
        const adoptPath = loadPathForEngine(comparedConfig.engine, modelId, loadPath);
        const runsPickedSettings = (status: InferenceStatusResponse) =>
          (status.engine ?? "auto") === (comparedConfig.engine ?? "auto") &&
          !residentSpeculativeNeedsRepair(
            status,
            normalizeSpeculativeType(pendingConfig?.speculativeType) ??
              readPersistedSpeculativeType(),
            (loadPath ?? modelId).toLowerCase().endsWith(".gguf"),
          ) &&
          residentRuntimeMatchesConfig(status, comparedConfig, {
            speculativeType: readPersistedSpeculativeType(),
            gpuMemoryMode: "auto",
            gpuLayers: GPU_LAYERS_AUTO,
            nCpuMoe: 0,
            resolveContextLength: (customContextLength) => {
              const live = useChatRuntimeStore.getState();
              const platform = usePlatformStore.getState();
              const residentIsGguf =
                (status.is_gguf ?? false) || isGgufEngine(status.engine);
              return resolveLoadMaxSeqLength({
                modelId,
                ggufVariant,
                isGguf: residentIsGguf,
                customContextLength,
                isMlx: isServedByMlx(
                  residentIsGguf,
                  platform.deviceType,
                  platform.chatOnlyReason,
                  platform.mlxInference,
                ),
                pinnedMaxSeqLength: normalizeMaxSeqLength(
                  pendingConfig
                    ? pendingConfig.maxSeqLength
                    : resolveInitialConfig(modelId, ggufVariant).config
                        .maxSeqLength,
                ),
                defaultMaxSeqLength: live.params.maxSeqLength || DEFAULT_MAX_SEQ_LENGTH,
              });
            },
            parallelSlots: managedFlags?.defaultParallelSlots || null,
            splitRatio:
              pendingConfig?.tensorSplit !== undefined
                ? pendingConfig.tensorSplit
                : resetsPerModelSettings
                  ? null
                  : useChatRuntimeStore.getState().splitRatio,
            reconcileGpuIds: (ids, savedIndexKind) =>
              reconcilePersistedGpuIds(
                ids,
                savedIndexKind,
                status.is_diffusion ?? false,
                status.is_gguf === true && !ggufOnManagedEngine(true, status.engine),
              ),
            defaultEngineGpuIds: defaultEngineGpuIds(),
            normalizeSpeculative: normalizeSpeculativeType,
          });
        const adoptable = (status: InferenceStatusResponse) =>
          (status.loading?.length ?? 0) === 0 &&
          (reopensNativeFile ||
            residentModelMatchesPick(status, {
              id: modelId,
              loadPath: adoptPath,
              ggufVariant,
            })) &&
          status.audio_probe_pending !== true &&
          (adoptOnly || runsPickedSettings(status));
        if (forceReload) {
          if (
            residentStatus &&
            takesOnlyNewReasoningBudget(residentStatus, comparedConfig, adoptable) &&
            !(await readServerWideReloadHints())
          ) {
            // MLX takes it between replies, llama-server also during one.
            budgetOnly = residentStatus.is_gguf ? "running" : "idle";
          }
        } else if (
          residentStatus &&
          adoptable(residentStatus) &&
          (adoptOnly || !(await readServerWideReloadHints()))
        ) {
          const confirmedStatus = await readPickStatus();
          if (confirmedStatus && adoptable(confirmedStatus)) {
            if (rivalLoadStarted()) return;
            if (modelSelectionIntentEpoch !== loadIntentId) return;
            if (adoptOnly && (loadInFlight() || !stillWanted())) {
              restorePreviousConfig();
              return;
            }
            const keepsPickedGpus =
              pickedGpuIds !== undefined && (!adoptOnly || runsPickedSettings(confirmedStatus));
            // Restore before hydrating, so resident status wins over the staged config.
            restorePreviousConfig();
            // maxSeqLength is client-side and no status echoes it.
            const pickedMaxSeqLength =
              normalizeMaxSeqLength(pendingConfig?.maxSeqLength) ??
              defaultInferenceParams.maxSeqLength;
            const restored = useChatRuntimeStore.getState();
            if (restored.params.maxSeqLength !== pickedMaxSeqLength) {
              restored.setParams({
                ...restored.params,
                maxSeqLength: pickedMaxSeqLength,
              });
            }
            const { activeGgufVariant: previousGgufVariant } = restored;
            const leavesModel =
              modelId !== selectedCheckpoint ||
              (previousGgufVariant &&
                previousGgufVariant !== (confirmedStatus.gguf_variant ?? null));
            const file = fileAccessByLoad.get(confirmedStatus.native_load_id ?? "");
            useChatRuntimeStore.setState({
              activeLoadId: adoptPath === modelId ? null : adoptPath,
              ...(file ?? (leavesModel ? NO_FILE_ACCESS : {})),
            });
            useChatRuntimeStore
              .getState()
              .setCheckpoint(modelId, confirmedStatus.gguf_variant, { pickedInChat });
            applyActiveModelStatusToStore(confirmedStatus, {
              previousCheckpoint: selectedCheckpoint,
              previousGgufVariant,
            });
            syncModelCapabilities(modelId, confirmedStatus);
            // Keep the pick's GPU selection; hydration would widen it back.
            if (keepsPickedGpus) {
              const picked = reconcilePersistedGpuIds(
                pickedGpuIds,
                pendingConfig?.selectedGpuIndexKind,
                confirmedStatus.is_diffusion ?? false,
                confirmedStatus.is_gguf === true &&
                  !ggufOnManagedEngine(true, confirmedStatus.engine),
              );
              const hydrated = useChatRuntimeStore.getState();
              if (!sameGpuSelection(hydrated.selectedGpuIds, picked)) {
                useChatRuntimeStore.setState({
                  selectedGpuIds: picked,
                  loadedGpuIds: picked,
                });
              }
            }
            // Adopting completes the replacement without a load run; consume the inherited rollback.
            pendingReplacementRollback = null;
            useChatRuntimeStore.setState({
              modelsError: null,
              lastModelLoadError: null,
            });

            void refreshContextUsage({ afterModelLoad: true });
            return;
          }
        }
      }
      if (adoptOnly) {
        if (modelSelectionIntentEpoch === loadIntentId) {
          restorePreviousConfig();
          if (pendingReplacementRollback?.residentUnloaded === false) {
            pendingReplacementRollback = null;
          }
        }
        return;
      }

      // Hold the lifecycle lease through confirmation and loading. Wait, bounded, or both picks are lost.
      let lifecycleLease: ModelLifecycleLease | null = null;
      while (lifecycleLease === null) {
        if (leftAccount()) return;
        lifecycleLease = useChatRuntimeStore
          .getState()
          .beginModelLoading("preparing");
        if (lifecycleLease !== null) break;
        if (modelSelectionIntentEpoch !== loadIntentId) return;
        await new Promise<void>((resolve) => {
          let settled = false;
          const unsubscribe = useChatRuntimeStore.subscribe((state) => {
            if (settled || state.modelLoading) return;
            settled = true;
            unsubscribe();
            resolve();
          });
          setTimeout(() => {
            if (settled) return;
            settled = true;
            unsubscribe();
            resolve();
          }, PREFLIGHT_LEASE_RETRY_MS);
        });
        if (modelSelectionIntentEpoch !== loadIntentId) return;
      }
      if (lifecycleLease === null) {
        restorePreviousConfig();
        toast.info("A model is loading", {
          description: "Wait for it to finish or cancel it first.",
        });
        return;
      }
      loadLifecycleLeaseRef.current = lifecycleLease;
      const releasePreflightLifecycleLease = () => {
        if (loadLifecycleLeaseRef.current !== lifecycleLease) {
          return;
        }
        loadLifecycleLeaseRef.current = null;
        useChatRuntimeStore.getState().endModelLoading(lifecycleLease);
      };

      let stopDecision: Awaited<
        ReturnType<typeof confirmStopRunningChatsIfNeeded>
      >;
      const { keepModelsLoaded, loadedModels: loadedNow, params: paramsNow } =
        useChatRuntimeStore.getState();
      // Run settings force a reload even for a model that is not loaded yet.
      const reloadsLoaded =
        forceReload &&
        (reopensNativeFile ||
          pickStatus === null ||
          pickIsLoaded(pickStatus, loadedNow, { id: modelId, loadPath, ggufVariant }));
      // vLLM and SGLang always replace loaded models, so keep the running-chat prompt.
      let keepsOthers =
        keepModelsLoaded && !reloadsLoaded && (paramsNow.engine ?? "auto") === "auto";
      let switchingNote = keepsOthers ? "Keeping the loaded models." : "Switching models.";
      // Reloading one of several stops only its chats. Check the reload target: the API page reloads any row.
      const touchesOnlySelected =
        reloadsLoaded && !isExternalModelId(modelId) && loadedNow.length > 1;
      try {
        stopDecision = keepsOthers || budgetOnly === "running"
          ? {
              proceed: true,
              forceCancelActive: false,
              promptQueueThreadIds: [],
              preStreamRunTokens: [],
            }
          : await confirmStopRunningChatsIfNeeded(
              reloadsLoaded ? "Applying these settings" : "Loading a different model",
              "reload",
              touchesOnlySelected
                ? servedCheckpoint(loadedNow, modelId, ggufVariant)
                : undefined,
            );
      } catch (error) {
        releasePreflightLifecycleLease();
        throw error;
      }
      if (leftAccount()) {
        releasePreflightLifecycleLease();
        return;
      }
      if (!stopDecision.proceed) {
        modelLoadCancelEpoch += 1;
        releasePreflightLifecycleLease();
        restorePreviousConfig();
        if (
          modelSelectionIntentEpoch === loadIntentId &&
          pendingReplacementRollback?.residentUnloaded === false
        ) {
          pendingReplacementRollback = null;
        }
        return;
      }
      const keepsModel = budgetOnly !== null && !stopDecision.forceCancelActive;
      if (keepsModel) {
        keepsOthers = true;
        forceReload = false;
      }
      // Re-check the tracked picker for a load that was already starting.
      try {
        if (rivalLoadStarted() || modelSelectionIntentEpoch !== loadIntentId) {
          releasePreflightLifecycleLease();
          return;
        }
      } catch (error) {
        releasePreflightLifecycleLease();
        throw error;
      }
      let forceCancelActive = stopDecision.forceCancelActive;

      const explicitIsLora =
        typeof selection === "string" ? undefined : selection.isLora;
      const extraLoadingDescription =
        typeof selection === "string" ? undefined : selection.loadingDescription;
      const isDownloaded =
        typeof selection === "string" ? false : selection.isDownloaded ?? false;
      const model = models.find((entry) => entry.id === modelId);
      const lora = loras.find((entry) => entry.id === modelId);
      // A native path token means a local GGUF even without ".gguf".
      const isGguf =
        explicitIsGguf ??
        (ggufVariant != null ||
          nativePathToken != null ||
          model?.isGguf === true);
      const loraIsAdapter = lora?.exportType === "lora";
      let isLora =
        explicitIsLora ?? model?.isLora ?? loraIsAdapter ?? false;
      const displayName = model?.name || lora?.name || modelId;
      const toastDisplayName = shortModelLabel(displayName);
      const currentRollbackState = useChatRuntimeStore.getState();
      const inheritedPendingRollback = pendingReplacementRollback;
      if (inheritedPendingRollback?.config) {
        previousConfigForReplacement = inheritedPendingRollback.config;
      }
      const currentCheckpoint = currentRollbackState.params.checkpoint;
      const previousCheckpoint = inheritedPendingRollback
        ? inheritedPendingRollback.checkpoint
        : currentCheckpoint;
      const previousVariant = inheritedPendingRollback
        ? (inheritedPendingRollback.variant ?? null)
        : (currentRollbackState.activeGgufVariant ?? null);
      const reloadingSameModel =
        previousCheckpoint === modelId &&
        (ggufVariant ?? null) === (previousVariant ?? null);
      const previousModel = previousCheckpoint
        ? models.find((entry) => entry.id === previousCheckpoint)
        : undefined;
      const previousLora = previousCheckpoint
        ? loras.find((entry) => entry.id === previousCheckpoint)
        : undefined;
      const previousIsLora =
        previousModel?.isLora ?? (previousLora?.exportType === "lora");
      const isCachedLora = isLora && isLocal;
      let loadingDescription = [
        currentCheckpoint ? switchingNote : null,
        extraLoadingDescription ?? null,
        isDownloaded ? "Loading cached model into memory." : null,
        !isDownloaded && isCachedLora ? "Loading trained model into memory." : null,
      ]
        .filter(Boolean)
        .join(" ");
      setModelsError(null);
      setLastModelLoadError(null);
      setFailedModelLoad(null);
      setLoadToastDismissedState(false);
      const loadInfo = {
        id: modelId,
        displayName,
        isDownloaded,
        isCachedLora,
        ggufVariant: ggufVariant ?? null,
        nativePathToken: nativePathToken ?? null,
      };
      setLoadingModel(loadInfo);
      useChatRuntimeStore.getState().setLoadingModelPick(pickOf(loadInfo));
      setLoadProgress(
        isDownloaded || isCachedLora
          ? { percent: null, label: null, phase: "starting" }
          : { percent: 0, label: "Preparing download", phase: "downloading" },
      );
      loadingModelRef.current = loadInfo;
      const abortCtrl = new AbortController();
      loadAbortRef.current = abortCtrl;
      let markLoadRunSettled = () => {};
      const loadRunSettled = new Promise<void>((resolve) => {
        markLoadRunSettled = resolve;
      });
      const loadRun: ActiveModelLoadRun = {
        attemptId: loadIntentId,
        intentId: loadIntentId,
        abortController: abortCtrl,
        cancelPromise: null,
        rollbackCheckpoint: previousCheckpoint,
        rollbackConfig: previousConfigForReplacement,
        // clearCheckpoint() drops activeGgufVariant, so the run carries it.
        rollbackVariant: previousVariant,
        rollbackLoadId: inheritedPendingRollback
          ? inheritedPendingRollback.loadId ?? null
          : currentRollbackState.activeLoadId ?? null,
        rollbackNativePathToken: inheritedPendingRollback
          ? inheritedPendingRollback.nativePathToken ?? null
          : currentRollbackState.activeNativePathToken ?? null,
        rollbackNativePathExpiresAtMs: inheritedPendingRollback
          ? inheritedPendingRollback.nativePathExpiresAtMs ?? null
          : currentRollbackState.activeNativePathExpiresAtMs ?? null,
        rollbackLoadedState: inheritedPendingRollback?.loadedState ?? currentRollbackState,
        residentModelUnloaded: inheritedPendingRollback?.residentUnloaded === true,
        downloadKeepsResident: false,
        forceCancelActive,
        settledPromise: loadRunSettled,
        markSettled: markLoadRunSettled,

        requestId: createNavigationNonce(),
        loadAttemptPath: null,
      };
      activeLoadRunRef.current = loadRun;
      pendingReplacementRollback = null;
      const postLoadRefresh = { needed: false };
      let progressModelIds = [modelId];
      let mlxLoadProgress = false;
      const liveBeforeLoad = useChatRuntimeStore.getState();
      const switchesModel = Boolean(
        liveBeforeLoad.params.checkpoint &&
          (liveBeforeLoad.params.checkpoint !== modelId ||
            (liveBeforeLoad.activeGgufVariant ?? null) !== (ggufVariant ?? null)),
      );
      if (
        (typeof selection === "string" || !selection.config) &&
        !keepSpeculative &&
        (((liveBeforeLoad.params.engine ?? "auto") !== "auto" && switchesModel) ||
          // An unload keeps the precision, so 16-bit resets either way.
          (liveBeforeLoad.params.loadIn4bit === false &&
            (switchesModel || !liveBeforeLoad.params.checkpoint)))
      ) {
        liveBeforeLoad.setParams({
          ...liveBeforeLoad.params,
          engine: "auto",
          enginePrecision: "auto",
          engineParallelism: "tensor",
          engineKvCacheDtype: "auto",
          engineSeed: null,
          engineGpuMemoryUtilization: null,
          engineMtp: "auto",
          engineParallelRequests: null,
          loadIn4bit: true,
        });
      }
      const requestedEngine =
        (typeof selection !== "string" ? selection.config?.engine : undefined) ??
        useChatRuntimeStore.getState().params.engine ?? "auto";
      const managedLoad = !isGguf && requestedEngine !== "auto";
      let engineSwitched = false;
      let downloadComplete = isDownloaded || isCachedLora || managedLoad;
      let cpuFallbackReason: CpuFallbackReason | null = null;
      let mmprojFallbackReason: MmprojFallbackReason | null = null;
      let offloadCounts: OffloadCounts = {};
      let progressEngramPrecision: string | null = null;
      try {
        async function performLoad(): Promise<void> {
          if (abortCtrl.signal.aborted) throw new Error("Cancelled");
          let previousWasUnloaded =
            inheritedPendingRollback?.residentUnloaded === true;
          const pendingLoadConfig =
            typeof selection !== "string" ? selection.config : undefined;
          // Every rollback read below uses the INHERITED target, never this pick's own previousConfig.
          const rollbackConfig = previousConfigForReplacement;
          const previousNParallel =
            rollbackConfig
              ? (rollbackConfig.nParallel ?? null)
              : useChatRuntimeStore.getState().nParallel;
          const previousReasoningBudget =
            rollbackConfig
              ? rollbackConfig.reasoningBudget
              : useChatRuntimeStore.getState().reasoningBudget;
          const previousReasoningBudgetMessage =
            rollbackConfig
              ? rollbackConfig.reasoningBudgetMessage
              : useChatRuntimeStore.getState().reasoningBudgetMessage;
          const previousNBatch =
            rollbackConfig
              ? (rollbackConfig.nBatch ?? null)
              : useChatRuntimeStore.getState().nBatch;
          const previousNUbatch =
            rollbackConfig
              ? (rollbackConfig.nUbatch ?? null)
              : useChatRuntimeStore.getState().nUbatch;
          const previousServerTuning: ServerTuningValues =
            rollbackConfig ?? useChatRuntimeStore.getState();
          const previousMlxKvQuant = rollbackConfig
            ? (rollbackConfig.mlxKvQuant ?? null)
            : useChatRuntimeStore.getState().mlxKvQuant;
          const previousMlxInt8Prefill = rollbackConfig
            ? (rollbackConfig.mlxInt8Prefill ?? false)
            : useChatRuntimeStore.getState().mlxInt8Prefill;
          const previousMlxAnePrefill = rollbackConfig
            ? (rollbackConfig.mlxAnePrefill ?? false)
            : useChatRuntimeStore.getState().mlxAnePrefill;
          const previousMlxFastVerify = rollbackConfig
            ? (rollbackConfig.mlxFastVerify ?? false)
            : useChatRuntimeStore.getState().mlxFastVerify;
          const previousMlxPleOffload = rollbackConfig
            ? (rollbackConfig.mlxPleOffload ?? null)
            : useChatRuntimeStore.getState().mlxPleOffload;
          const previousMlxExpertOffload = rollbackConfig
            ? (rollbackConfig.mlxExpertOffload ?? null)
            : useChatRuntimeStore.getState().mlxExpertOffload;
          // An unclassifiable GGUF may be DiffusionGemma; don't llama.cpp-filter its pick.
          let ggufDiffusionUnknown = false;
          if (isGguf && isDiffusion === undefined) {
            // Prepare the token: the Hub 401s an invalid header even for public repos.
            const staged = await fetchGgufStagedMetadata({
              model_path: loadPath,
              gguf_variant: ggufVariant ?? null,
              hf_token: hfToken,
              nativePathToken: nativePathToken ?? null,
            });
            isDiffusion = staged.isDiffusion;
            ggufDiffusionUnknown = staged.diffusionUnknown;
          }
          if (abortCtrl.signal.aborted) throw new Error("Cancelled");
          const targetIsDiffusion = isDiffusion === true;
          if (pendingLoadConfig) {
            applyPerModelConfigToRuntime(pendingLoadConfig, {
              isDiffusion: targetIsDiffusion,
            });
          }
          const currentCheckpoint =
            useChatRuntimeStore.getState().params.checkpoint;
          const stateBeforeUnload = useChatRuntimeStore.getState();
          const rollbackState = inheritedPendingRollback?.loadedState ?? stateBeforeUnload;
          const platform = usePlatformStore.getState();
          let trustRemoteCode = stateBeforeUnload.params.trustRemoteCode ?? false;
          let approvedRemoteCodeFingerprint: string | null = null;
          const pinnedMaxSeqLength = normalizeMaxSeqLength(
            pendingLoadConfig
              ? pendingLoadConfig.maxSeqLength
              : resolveInitialConfig(modelId, ggufVariant).config.maxSeqLength,
          );
          const maxSeqLength =
            pinnedMaxSeqLength ?? stateBeforeUnload.params.maxSeqLength;
          const previousActiveNativePathToken = inheritedPendingRollback
            ? inheritedPendingRollback.nativePathToken ?? null
            : stateBeforeUnload.activeNativePathToken;
          const previousActiveLoadId = inheritedPendingRollback
            ? inheritedPendingRollback.loadId ?? null
            : stateBeforeUnload.activeLoadId;
          const previousActiveNativePathExpiresAtMs = inheritedPendingRollback
            ? inheritedPendingRollback.nativePathExpiresAtMs ?? null
            : stateBeforeUnload.activeNativePathExpiresAtMs;
          const previousIsGguf =
            previousModel?.isGguf === true
            || previousVariant != null
            || previousActiveNativePathToken != null
            || (previousCheckpoint?.toLowerCase().endsWith(".gguf") ?? false);
          const previousMaxSeqLength =
            previousConfigForReplacement?.maxSeqLength ?? maxSeqLength;
          const previousIsMlx = residentIsServedByMlx(
            previousIsGguf,
            platform.deviceType,
            platform.chatOnlyReason,
            rollbackState.loadedIsMlx,
            platform.mlxInference,
          );
          const previousPin = rollbackState.loadedCustomContextLength;
          // Strata echoes the request back as a pin, so its Auto load must roll back as 0.
          const rollbackMaxSeqLength = isGgufEngine(rollbackState.loadedEngine)
            ? (previousPin ?? 0)
            : previousIsGguf
              ? resolveFitMaxSeqLength(
                  previousIsGguf,
                  rollbackState.loadedGpuMemoryMode ?? "auto",
                  rollbackState.loadedGpuLayers ?? GPU_LAYERS_AUTO,
                  rollbackState.loadedCustomContextLength,
                  rollbackState.loadedContextLength ?? 0,
                )
              : (previousPin ??
                unpinnedLoadContext(false, previousIsMlx, previousMaxSeqLength));
          const previousModelRequiresTrustRemoteCode =
            stateBeforeUnload.modelRequiresTrustRemoteCode;
          // Snapshot at click time: React may not have flushed NumericValueInput's blur commit.
          let loadChatTemplateOverride =
            pendingLoadConfig?.chatTemplateOverride?.trim()
              ? pendingLoadConfig.chatTemplateOverride
              : stateBeforeUnload.chatTemplateOverride;
          let loadKvCacheDtype =
            pendingLoadConfig?.kvCacheDtype ?? stateBeforeUnload.kvCacheDtype;
          let loadMlxKvQuant =
            pendingLoadConfig
              ? pendingLoadConfig.mlxKvQuant ?? null
              : stateBeforeUnload.mlxKvQuant;
          let loadMlxInt8Prefill = pendingLoadConfig
            ? (pendingLoadConfig.mlxInt8Prefill ?? false)
            : stateBeforeUnload.mlxInt8Prefill;
          let loadMlxAnePrefill = pendingLoadConfig
            ? (pendingLoadConfig.mlxAnePrefill ?? false)
            : stateBeforeUnload.mlxAnePrefill;
          let loadMlxFastVerify = pendingLoadConfig
            ? (pendingLoadConfig.mlxFastVerify ?? false)
            : stateBeforeUnload.mlxFastVerify;
          let loadMlxPleOffload = pendingLoadConfig
            ? (pendingLoadConfig.mlxPleOffload ?? null)
            : stateBeforeUnload.mlxPleOffload;
          let loadMlxExpertOffload = pendingLoadConfig
            ? (pendingLoadConfig.mlxExpertOffload ?? null)
            : stateBeforeUnload.mlxExpertOffload;
          let loadCustomContextLength =
            pendingLoadConfig?.customContextLength ??
            stateBeforeUnload.customContextLength;
          const loadContextLength = stateBeforeUnload.loadedContextLength;
          const loadTensorParallel = targetIsDiffusion
            ? false
            : (pendingLoadConfig?.tensorParallel ??
              stateBeforeUnload.tensorParallel);
          const loadSwitchesModelOrVariant = Boolean(
            currentCheckpoint &&
              (currentCheckpoint !== modelId ||
                (stateBeforeUnload.activeGgufVariant ?? null) !==
                  (ggufVariant ?? null)) &&
              !keepSpeculative,
          );
          const loadDisableVision = targetIsDiffusion
            ? false
            : (pendingLoadConfig?.disableVision ??
              (loadSwitchesModelOrVariant
                ? DEFAULT_PER_MODEL_CONFIG.disableVision
                : stateBeforeUnload.disableVision));
          const loadActiveGgufVariant = stateBeforeUnload.activeGgufVariant;
          // Another model's Manual must not reach this one.
          const loadGpuMemoryMode = pendingLoadConfig
            ? (pendingLoadConfig.gpuMemoryMode ?? "auto")
            : loadSwitchesModelOrVariant
              ? "auto"
              : stateBeforeUnload.gpuMemoryMode;
          let loadGpuLayers =
            pendingLoadConfig?.gpuLayers ?? stateBeforeUnload.gpuLayers;
          let loadNCpuMoe =
            pendingLoadConfig?.nCpuMoe ?? stateBeforeUnload.nCpuMoe;
          let loadSplitRatio =
            pendingLoadConfig?.tensorSplit !== undefined
              ? pendingLoadConfig.tensorSplit
              : stateBeforeUnload.splitRatio;
          // Drop stale cross-host GPU picks before /load; warm the device cache first.
          if (
            pendingLoadConfig?.selectedGpuIds !== undefined ||
            stateBeforeUnload.selectedGpuIds != null
          ) {
            await ensureGpuDeviceCache();
          }
          const llamaGguf =
            isGguf &&
            !ggufDiffusionUnknown &&
            !ggufOnManagedEngine(true, stateBeforeUnload.params.engine);
          const stagedGpuIds =
            pendingLoadConfig?.selectedGpuIds !== undefined
              ? reconcilePersistedGpuIds(
                  pendingLoadConfig.selectedGpuIds,
                  pendingLoadConfig.selectedGpuIndexKind,
                  targetIsDiffusion,
                  llamaGguf,
                )
              : null;
          let loadSelectedGpuIds =
            pendingLoadConfig?.selectedGpuIds !== undefined
              ? stagedGpuIds
              : reconcilePersistedGpuIds(
                  stateBeforeUnload.selectedGpuIds,
                  stateBeforeUnload.selectedGpuIndexKind,
                  targetIsDiffusion,
                  llamaGguf,
                );
          loadSplitRatio = reconcileTensorSplit(
            loadSplitRatio,
            pendingLoadConfig?.selectedGpuIds !== undefined
              ? pendingLoadConfig.selectedGpuIds
              : stateBeforeUnload.selectedGpuIds,
            loadSelectedGpuIds,
          );
          let loadSpeculativeType =
            pendingLoadConfig?.speculativeType != null
              ? normalizeSpeculativeType(pendingLoadConfig.speculativeType)
              : stateBeforeUnload.speculativeType;
          let loadSpecDraftNMax =
            pendingLoadConfig?.specDraftNMax ?? stateBeforeUnload.specDraftNMax;
          let loadSpecDraftModel = stateBeforeUnload.specDraftModel;
          let loadNParallel =
            pendingLoadConfig?.nParallel ?? stateBeforeUnload.nParallel;
          let loadReasoningBudget =
            pendingLoadConfig?.reasoningBudget ??
            stateBeforeUnload.reasoningBudget;
          let loadReasoningBudgetMessage =
            pendingLoadConfig?.reasoningBudgetMessage ??
            stateBeforeUnload.reasoningBudgetMessage;
          // Keep undefined: the route keeps stored flags when the field is omitted.
          let loadLlamaExtraArgs = pendingLoadConfig?.llamaExtraArgs;
          if (
            isGguf &&
            !targetIsDiffusion &&
            loadLlamaExtraArgs != null &&
            loadLlamaExtraArgs.length > 0
          ) {
            try {
              const managed = await loadManagedLlamaFlags();
              const cleaned = sanitizeStoredExtraArgs(
                loadLlamaExtraArgs,
                managed?.managed ?? new Set<string>(),
                {
                  maxBytes: managed?.maxBytes,
                  windowsCommandBudget: managed?.windowsCommandBudget,
                },
              );
              if (cleaned.length !== loadLlamaExtraArgs.length) {
                loadLlamaExtraArgs = cleaned;
              }
            } catch {
              // A flag-catalogue outage must not stop the load.
            }
          }
          let loadNBatch =
            pendingLoadConfig?.nBatch ?? stateBeforeUnload.nBatch;
          let loadNUbatch =
            pendingLoadConfig?.nUbatch ?? stateBeforeUnload.nUbatch;
          let loadServerTuning: ServerTuningValues = {
            loadMode: pendingLoadConfig?.loadMode ?? stateBeforeUnload.loadMode,
            specDraftCacheDtype:
              pendingLoadConfig?.specDraftCacheDtype ??
              stateBeforeUnload.specDraftCacheDtype,
            ctxCheckpoints:
              pendingLoadConfig?.ctxCheckpoints ??
              stateBeforeUnload.ctxCheckpoints,
            cacheRam: pendingLoadConfig?.cacheRam ?? stateBeforeUnload.cacheRam,
            engramPrecision:
              pendingLoadConfig?.engramPrecision ??
              stateBeforeUnload.engramPrecision,
          };
          const loadIn4bitChoice = stateBeforeUnload.params.loadIn4bit !== false;
          const loadMlxPreserveDtype = pendingLoadConfig
            ? pendingLoadConfig.mlxPreserveDtype === true
            : !switchesModel && Boolean(liveBeforeLoad.params.checkpoint) &&
              stateBeforeUnload.mlxPreserveDtype;
          let loadEngineFields = {
            engine: stateBeforeUnload.params.engine ?? "auto",
            engine_precision: stateBeforeUnload.params.enginePrecision ?? "auto",
            engine_parallelism: stateBeforeUnload.params.engineParallelism ?? "tensor",
            ...engineLaunchFieldsFromParams(stateBeforeUnload.params),
            ...nonStackEngineFields(stateBeforeUnload.params.engine),
          };
          try {
            if (leftAccount()) throw new Error("Model selection account changed.");
            const validateNativePathLease = nativePathToken
              ? (await consumeNativePathToken(nativePathToken, "validate-model")).nativePathLease
              : undefined;
            const switchingModelOrVariant =
              currentCheckpoint !== modelId ||
              (loadActiveGgufVariant ?? null) !== (ggufVariant ?? null);
            const resetsPerModelSettings = Boolean(
              currentCheckpoint && switchingModelOrVariant && !keepSpeculative,
            );
            const persistedSpeculativeType = resetsPerModelSettings
              ? readPersistedSpeculativeType()
              : null;
            if (resetsPerModelSettings) {
              loadSpeculativeType =
                pendingLoadConfig?.speculativeType != null
                  ? normalizeSpeculativeType(pendingLoadConfig.speculativeType)
                  : persistedSpeculativeType;
              loadSpecDraftNMax = pendingLoadConfig?.specDraftNMax ?? null;
              loadNParallel = pendingLoadConfig?.nParallel ?? null;
              loadReasoningBudget = pendingLoadConfig?.reasoningBudget ?? -1;
              loadReasoningBudgetMessage =
                pendingLoadConfig?.reasoningBudgetMessage ?? "";
              loadNBatch = pendingLoadConfig?.nBatch ?? null;
              loadNUbatch = pendingLoadConfig?.nUbatch ?? null;
              loadServerTuning = {
                loadMode: pendingLoadConfig?.loadMode ?? null,
                specDraftCacheDtype:
                  pendingLoadConfig?.specDraftCacheDtype ?? null,
                ctxCheckpoints: pendingLoadConfig?.ctxCheckpoints ?? null,
                cacheRam: pendingLoadConfig?.cacheRam ?? null,
                engramPrecision: pendingLoadConfig?.engramPrecision ?? null,
              };
              loadKvCacheDtype = pendingLoadConfig?.kvCacheDtype ?? null;
              loadMlxKvQuant = pendingLoadConfig?.mlxKvQuant ?? null;
              loadMlxInt8Prefill = pendingLoadConfig?.mlxInt8Prefill ?? false;
              loadMlxAnePrefill = pendingLoadConfig?.mlxAnePrefill ?? false;
              loadMlxFastVerify = pendingLoadConfig?.mlxFastVerify ?? false;
              loadMlxPleOffload = pendingLoadConfig?.mlxPleOffload ?? null;
              loadMlxExpertOffload = pendingLoadConfig?.mlxExpertOffload ?? null;
              loadChatTemplateOverride =
                pendingLoadConfig?.chatTemplateOverride?.trim()
                  ? pendingLoadConfig.chatTemplateOverride
                  : null;
              loadCustomContextLength =
                pendingLoadConfig?.customContextLength ?? null;
              loadSelectedGpuIds = stagedGpuIds;
              loadGpuLayers = pendingLoadConfig?.gpuLayers ?? GPU_LAYERS_AUTO;
              loadNCpuMoe = pendingLoadConfig?.nCpuMoe ?? 0;
              loadSplitRatio = reconcileTensorSplit(
                pendingLoadConfig?.tensorSplit,
                pendingLoadConfig?.selectedGpuIds,
                stagedGpuIds,
              );
            }

            // The user's own pin, taken before the clamp; pin this, not the wire n_ctx.
            const targetIsMlx = isServedByMlx(
              isGguf,
              platform.deviceType,
              platform.chatOnlyReason,
              platform.mlxInference,
            );
            if (targetIsMlx && (pendingLoadConfig != null || switchingModelOrVariant)) {
              loadSpecDraftModel = pendingLoadConfig?.specDraftModel ?? null;
              if (loadSpeculativeType && pendingLoadConfig?.speculativeType == null) {
                loadSpeculativeType = resolveSpeculativeType(null, loadSpeculativeType, true);
              }
            }
            const explicitCtxPin = loadRequestContextPin(
              loadCustomContextLength,
              targetIsMlx,
              pinnedMaxSeqLength,
            );
            // After explicitCtxPin, so the kept resident context isn't recorded as the user's.
            loadCustomContextLength =
              fixedLayerContextPin({
                isGguf:
                  isGguf &&
                  !switchingModelOrVariant &&
                  !ggufOnManagedEngine(true, loadEngineFields.engine),
                gpuMemoryMode: loadGpuMemoryMode,
                gpuLayers: loadGpuLayers,
                customContextLength: loadCustomContextLength,
                activeLoadedContext: loadContextLength,
              }) ?? loadCustomContextLength;
            // A GGUF context can exceed maxSeqLength; sizing on it could pass /validate, unload, then fail /load.
            const effectiveMaxSeqLength = resolveLoadMaxSeqLength({
              modelId,
              ggufVariant,
              isGguf,
              customContextLength: loadCustomContextLength,
              isMlx: targetIsMlx,
              pinnedMaxSeqLength,
              defaultMaxSeqLength: unpinnedDefaultRequest(
                previousIsMlx,
                stateBeforeUnload.params.maxSeqLength,
                DEFAULT_MAX_SEQ_LENGTH,
              ),
            });
            const loadMaxSeqLength = resolveFitMaxSeqLength(
              isGguf,
              loadGpuMemoryMode,
              loadGpuLayers,
              loadCustomContextLength,
              effectiveMaxSeqLength,
            );
            const effectiveChatTemplateOverride =
              loadChatTemplateOverride?.trim() ? loadChatTemplateOverride : null;
            const loadRequest = (): LoadModelRequest => ({
              model_path: loadPathForEngine(
                engineForModel(loadEngineFields.engine, isGguf),
                modelId,
                loadPath,
              ),
              ...loadEngineFields,
              engine: engineForModel(loadEngineFields.engine, isGguf),
              hf_token: hfToken,
              max_seq_length: loadMaxSeqLength,
              open_chat_tokens: isGguf ? openChatTokens(useChatRuntimeStore.getState()) : undefined,
              load_in_4bit: loadEngineFields.engine === "auto" && loadIn4bitChoice,
              is_lora: isLora,
              gguf_variant: ggufVariant ?? null,
              trust_remote_code: trustRemoteCode,
              approved_remote_code_fingerprint: approvedRemoteCodeFingerprint,
              chat_template_override: templateOverrideForEngine(
                engineForModel(loadEngineFields.engine, isGguf),
                effectiveChatTemplateOverride,
              ),
              cache_type_kv: loadKvCacheDtype,
              mlx_kv_quant: loadMlxKvQuant ?? null,
              mlx_int8_prefill: loadMlxInt8Prefill,
              mlx_ane_prefill: loadMlxAnePrefill,
              mlx_fast_verify: loadMlxFastVerify,
              mlx_preserve_dtype: loadMlxPreserveDtype,
              mlx_ple_offload: loadMlxPleOffload,
              mlx_expert_offload: loadMlxExpertOffload,
              speculative_type: loadSpeculativeType,
              spec_draft_n_max: loadSpecDraftNMax,
              ...(targetIsMlx ? { spec_draft_model: loadSpecDraftModel } : {}),
              n_parallel: loadNParallel,
              ...llamaServerLoadFields(
                {
                  reasoningBudget: loadReasoningBudget,
                  reasoningBudgetMessage: loadReasoningBudgetMessage,
                  nBatch: loadNBatch,
                  nUbatch: loadNUbatch,
                  llamaExtraArgs: loadLlamaExtraArgs,
                  ...loadServerTuning,
                },
                {
                  isGguf,
                  isDiffusion: targetIsDiffusion,
                  isMlx: targetIsMlx,
                  engine: engineForModel(loadEngineFields.engine, isGguf),
                },
              ),
              tensor_parallel: loadTensorParallel,
              disable_vision: loadDisableVision,
              // A manual DiffusionGemma split keeps its layer count, or a training guard treats it as using the full GGUF.
              gpu_memory_mode: loadGpuMemoryMode,
              gpu_layers: loadGpuLayers,
              n_cpu_moe: loadNCpuMoe,
              tensor_split: loadSplitRatio ?? undefined,
              gpu_ids: loadSelectedGpuIds ?? undefined,
            });
            const validation = await validateModel({
              ...loadRequest(),
              nativePathLease: validateNativePathLease,
            });
            isLora = validation.is_lora ?? isLora;
            if (abortCtrl.signal.aborted) throw new Error("Cancelled");
            const engineOffer =
              !isGguf && loadEngineFields.engine === "auto"
                ? validation.managed_engine_offer
                : null;
            if (engineOffer) {
              toast(null, {
                id: toastId,
                ...modelLoadToastOptions(
                  renderLoadDescription(
                    "Waiting for an engine…",
                    `Choose how to run ${displayName}.`,
                  ),
                ),
              });
              const engine = await confirmManagedEngineIfNeeded(
                modelId,
                engineOffer,
                abortCtrl.signal,
              );
              if (abortCtrl.signal.aborted) throw new Error("Cancelled");
              if (engine) {
                toast(null, {
                  id: toastId,
                  ...modelLoadToastOptions(
                    renderLoadDescription("Starting model…", loadingDescription),
                  ),
                });
              }
              if (!engine) {
                throw new Error(
                  `${displayName} is quantized with ${engineOffer.quantization}, which the default engine cannot run. Set Inference engine to ${engineDisplayName(engineOffer.engines[0] ?? "vllm")} in its run settings to load it.`,
                );
              }
              loadEngineFields = {
                engine,
                engine_precision: "auto",
                engine_parallelism: "tensor",
                ...DEFAULT_ENGINE_LAUNCH_FIELDS,
              };
              engineSwitched = true;
              downloadComplete = true;
              if (keepsOthers) {
                stopDecision = await confirmStopRunningChatsIfNeeded(
                  "Loading a different model",
                  "reload",
                );
                if (abortCtrl.signal.aborted) throw new Error("Cancelled");
                if (!stopDecision.proceed) {
                  modelLoadCancelEpoch += 1;
                  // Declined before anything was unloaded: exit as a cancellation.
                  if (
                    modelSelectionIntentEpoch === loadIntentId &&
                    pendingReplacementRollback?.residentUnloaded === false
                  ) {
                    pendingReplacementRollback = null;
                  }
                  toast.dismiss(toastId);
                  resetLoadingUiForRun(loadRun);
                  abortCtrl.abort();
                  throw new Error("Cancelled");
                }
                keepsOthers = false;
                forceCancelActive = stopDecision.forceCancelActive;
                loadRun.forceCancelActive = forceCancelActive;
                loadingDescription = loadingDescription.replace(switchingNote, "Switching models.");
                switchingNote = "Switching models.";
              }
              if (!nativePathToken) {
                Object.assign(
                  validation,
                  await validateModel(loadRequest(), { signal: abortCtrl.signal }),
                );
                if (abortCtrl.signal.aborted) throw new Error("Cancelled");
              }
            }
            if (validation.mlx_loads_base_model) {
              mlxLoadProgress = true;
              const mlxBaseDescription = isLora
                ? `Loading the adapter with ${validation.mlx_loads_base_model} in place of its bitsandbytes base, downloading it first if needed.`
                : `Loading ${validation.mlx_loads_base_model} instead, downloading it first if needed.`;
              progressModelIds = isLora && !isLocal
                ? [modelId, validation.mlx_loads_base_model]
                : [validation.mlx_loads_base_model];
              downloadComplete = false;
              loadingDescription = [
                currentCheckpoint ? switchingNote : null,
                extraLoadingDescription ?? null,
                mlxBaseDescription,
              ]
                .filter(Boolean)
                .join(" ");
              setLoadProgress({
                percent: 0,
                label: "Preparing download",
                phase: "downloading",
              });
              toast.info("MLX cannot use 4-bit bitsandbytes weights", {
                description: mlxBaseDescription,
              });
            }
            // Upgrade consent runs before the security dialogs
            if (validation.requires_transformers_upgrade) {
              const upgraded = await confirmTransformersUpgradeIfNeeded({
                modelName: modelId,
                upgrade: validation.transformers_upgrade,
                trustRemoteCodeFallback:
                  validation.custom_code_fallback ??
                  validation.requires_trust_remote_code,
                forceCancelActive,
              });
              if (leftAccount()) throw new Error("Model selection account changed.");
              // The install unloads the previous model even on failure, so later exits must roll back.
              if (
                useTransformersUpgradeDialogStore
                  .getState()
                  .consumeServerUnloadedChat()
                && currentCheckpoint
              ) {
                loadRun.residentModelUnloaded = true;
                previousWasUnloaded = true;
              }
              if (!upgraded) {
                throw new Error(getTransformersUpgradeRequiredMessage(displayName));
              }
            }
            if (abortCtrl.signal.aborted) throw new Error("Cancelled");
            // Opens even with trustRemoteCode on: the worker needs the dialog's fingerprint.
            if (
              validation.requires_trust_remote_code
              || validation.requires_security_review
            ) {
              const approved = await confirmRemoteCodeIfNeeded({
                request: account?.request,
                active: account?.active,
                modelName: modelId,
                hfToken,
                requiresTrustRemoteCode: true,
                onApprove: (fp) => {
                  trustRemoteCode = true;
                  approvedRemoteCodeFingerprint = fp;
                },
              });
              if (!approved) {
                throw new Error(getTrustRemoteCodeRequiredMessage(displayName));
              }
            }
            if (validation.gguf_review && !(await confirmGgufReview(validation.gguf_review))) {
              throw new Error(ggufNotLoadedMessage(validation.gguf_review.model_name));
            }
            if (abortCtrl.signal.aborted) throw new Error("Cancelled");
            const loadNativePathLease = nativePathToken
              ? (await consumeNativePathToken(nativePathToken, "load-model")).nativePathLease
              : undefined;

            if (leftAccount()) throw new Error("Model selection account changed.");
            stopQueuedRuns(stopDecision, keepsOthers || touchesOnlySelected);
            if (currentCheckpoint && !keepsOthers) {
              // /load fetches a missing GGUF before stopping the resident; failed download keeps it.
              loadRun.downloadKeepsResident = isGguf && !downloadComplete;
              // With chats generating, skip this unload so a rejected target truncates nothing.
              if (!forceCancelActive && !touchesOnlySelected && !loadRun.downloadKeepsResident) {
                await unloadModel({ model_path: currentCheckpoint });
                loadRun.residentModelUnloaded = true;
              }
              // Set either way: /load can still leave no model resident
              previousWasUnloaded = true;
            }
            if (abortCtrl.signal.aborted) throw new Error("Cancelled");

            if (resetsPerModelSettings) {
              useChatRuntimeStore.setState({
                speculativeType: persistedSpeculativeType,
                loadedSpeculativeType: persistedSpeculativeType,
                specDraftNMax: null,
                loadedSpecDraftNMax: null,
                specDraftModel: null,
                loadedSpecDraftModel: null,
                nParallel: null,
                loadedNParallel: null,
                reasoningBudget: -1,
                loadedReasoningBudget: null,
                loadedReasoningBudgetRequested: null,
                reasoningBudgetMessage: "",
                loadedReasoningBudgetMessage: null,
                loadedReasoningBudgetMessageRequested: null,
                nBatch: null,
                loadedNBatch: null,
                nUbatch: null,
                loadedNUbatch: null,
                ...clearedServerTuningState(),
                selectedGpuIds: null,
                selectedGpuIndexKind: null,
                gpuLayers: GPU_LAYERS_AUTO,
                nCpuMoe: 0,
                splitRatio: null,
                customContextLength: null,
              });
            }
            if (!keepsOthers && !touchesOnlySelected) {
              requestLocalPromptQueueStop();
            }
            if (lifecycleLease !== null) {
              chatModelLifecycleGate.markLoading(lifecycleLease);
            }
            // Bind the request ID before the POST so an early cancel lands as a backend tombstone.
            const loadedPath = loadRequest().model_path;
            loadRun.loadAttemptPath = loadedPath;

            progressEngramPrecision = loadRequest().engram_precision ?? null;
            const loadResponse = await loadModel({
              ...loadRequest(),
              load_request_id: loadRun.requestId,
              nativePathLease: loadNativePathLease,
              force_cancel_active: forceCancelActive,
              force_reload: forceReload,
              alongside: keepModelsLoaded || touchesOnlySelected,
            });
            cpuFallbackReason = loadResponse.cpu_fallback_reason ?? null;
            mmprojFallbackReason = loadResponse.mmproj_fallback_reason ?? null;
            offloadCounts = offloadCountsFrom(loadResponse);
            const evictedSlots = evictedSlotsFrom(loadResponse);
            toastEvicted(evictedSlots);
            resyncEvicted(evictedSlots, "chat");

            if (abortCtrl.signal.aborted) throw new Error("Cancelled");

            // Save the requested spec mode, not the echo, and never from per-model config or MLX.
            if (!(keepSpeculative || targetIsMlx)) {
              saveSpeculativeType(loadSpeculativeType);
            }

            const currentParams = useChatRuntimeStore.getState().params;
            const loadedFields = loadedContextFields(loadResponse);
            const loadedContextCap = replayMaxTokensCap(
              loadedFields.loadedContextLength ??
                (!loadResponse.is_gguf && effectiveMaxSeqLength > 0
                  ? effectiveMaxSeqLength
                  : null),
            );
            setParams(
              {
                ...mergeBackendRecommendedInference({
                  current: currentParams,
                  response: loadResponse,
                  modelId,
                  presetSource: useChatRuntimeStore.getState().activePresetSource,
                  presetEditedKeys: useChatRuntimeStore.getState().presetEditedKeys,
                  loadedContextLength: loadedFields.loadedContextLength,
                }),
                ...(isGguf
                  ? {}
                  : {
                      maxSeqLength: loadedContextForParams(
                        loadedFields.loadedContextLength,
                        loadMaxSeqLength,
                        currentParams.maxSeqLength,
                      ),
                    }),
              },
              {
                fromModelDefaults: true,
                ggufVariant: loadResponse.gguf_variant ?? ggufVariant ?? null,
                maxTokensCap: loadedContextCap,
              },
            );
            const committedSlots =
              ((loadResponse.is_gguf ?? false) && !(loadResponse.is_diffusion ?? false)) ||
              (loadResponse.is_mlx ?? false)
                ? (loadNParallel ?? null)
                : null;
            const committedNBatch =
              ((loadResponse.is_gguf ?? false) &&
                !(loadResponse.is_diffusion ?? false)) ||
              (loadResponse.is_mlx ?? false)
                ? (loadNBatch ?? null)
                : null;
            const committedNUbatch =
              ((loadResponse.is_gguf ?? false) &&
                !(loadResponse.is_diffusion ?? false)) ||
              (loadResponse.is_mlx ?? false)
                ? (loadNUbatch ?? null)
                : null;
            const committedServerTuning =
              (loadResponse.is_gguf ?? false) &&
              !(loadResponse.is_diffusion ?? false)
                ? committedServerTuningState(loadServerTuning)
                : (loadResponse.is_mlx ?? false)
                  ? committedMlxServerTuningState(loadServerTuning)
                  : clearedServerTuningState();
            const keepCustomCtx = resolveExplicitCtxPin(
              loadResponse.is_gguf || targetIsMlx || isGgufEngine(loadResponse.engine)
                ? explicitCtxPin
                : null,
            );
            const reasoningAlwaysOn = loadResponse.reasoning_always_on ?? false;
            const supportsReasoning = loadResponse.supports_reasoning ?? false;
            const supportsPreserveThinking =
              loadResponse.supports_preserve_thinking ?? false;
            const supportsTools = loadResponse.supports_tools ?? false;
            const { reasoningStyle, reasoningEffortLevels, supportsReasoningOff } =
              reasoningCapsFromLoad(loadResponse);
            const existingReasoningEffort =
              (pinHoldsLiveEffort() ? takeEffortDisplacedByPin() : null) ??
              useChatRuntimeStore.getState().reasoningEffort;
            const clampedReasoningEffort =
              reasoningStyle === "enable_thinking_effort" ||
              reasoningStyle === "reasoning_effort"
                ? ((reloadingSameModel
                    ? null
                    : localReasoningEffort(
                        [loadPath, modelId],
                        reasoningEffortLevels,
                        loadResponse.reasoning_effort_default,
                      )) ??
                  reasoningEffortOnLoad(
                    existingReasoningEffort,
                    reasoningEffortLevels,
                    loadResponse.reasoning_effort_default,
                    !reloadingSameModel,
                  ))
                : clampLocalReasoningEffort(existingReasoningEffort);
            const nextReasoningEnabled = resolveReasoningEnabledOnLoad({
              reasoningAlwaysOn,
              supportsReasoning,
              supportsReasoningOff,
              pinned:
                pinnedReasoningEnabled(loadPath) ??
                pinnedReasoningEnabled(modelId),
              reloadingSameModel:
                reloadingSameModel ||
                (previousCheckpoint === loadPath &&
                  (ggufVariant ?? null) === (previousVariant ?? null)),
              previousEnabled: stateBeforeUnload.reasoningEnabled,
              reasoningDefault: reasoningDefaultOnLoad(modelId, supportsReasoning),
            });
            rememberApprovedRemoteCode(modelId, approvedRemoteCodeFingerprint);
            // A later rollback reads the snapshot path, not the model id.
            rememberApprovedRemoteCode(loadPath, approvedRemoteCodeFingerprint);
            rememberFileAccess(loadResponse.native_load_id, nativePathToken, nativePathExpiresAtMs);
            useChatRuntimeStore.setState({
              ...loadedModelState(loadResponse),
              modelRequiresTrustRemoteCode:
                loadResponse.requires_trust_remote_code ?? false,
              reasoningEnabled: nextReasoningEnabled,
              reasoningEffort: clampedReasoningEffort,
              ...(reloadingSameModel && supportsPreserveThinking
                ? { preserveThinking: stateBeforeUnload.preserveThinking }
                : {}),
              ...(reloadingSameModel && supportsTools && !stateBeforeUnload.deepResearchEnabled
                ? {
                    toolsEnabled: stateBeforeUnload.toolsEnabled,
                    codeToolsEnabled: stateBeforeUnload.codeToolsEnabled,
                  }
                : resolveToolsEnabledOnLoad(supportsTools)),
              // Keep the click-time value: adopting the resolved echo would pin a blank control.
              nParallel: committedSlots,
              loadedNParallel: committedSlots,
              ...committedReasoningBudget(
                loadResponse,
                loadResponse.is_gguf || loadResponse.is_mlx
                  ? {
                      reasoningBudget: loadReasoningBudget,
                      reasoningBudgetMessage: loadReasoningBudgetMessage,
                    }
                  : null,
              ),
              nBatch: committedNBatch,
              loadedNBatch: committedNBatch,
              ...committedServerTuning,
              // Omitted fields inherit the resident's list; an explicit [] stays empty, not null.
              loadedLlamaExtraArgs:
                loadResponse.requested_llama_extra_args !== undefined
                  ? (loadResponse.requested_llama_extra_args ?? [])
                  : loadLlamaExtraArgs !== undefined
                    ? (loadLlamaExtraArgs ?? [])
                    : resetsPerModelSettings
                      ? null
                      : (stateBeforeUnload.loadedLlamaExtraArgs ?? null),
              nUbatch: committedNUbatch,
              loadedNUbatch: committedNUbatch,
              customContextLength: keepCustomCtx,
              loadedCustomContextLength: keepCustomCtx,
              chatTemplateOverride: effectiveChatTemplateOverride,
              loadedChatTemplateOverride: effectiveChatTemplateOverride,
              activeLoadId: loadedPath === modelId ? null : loadedPath,
              activeNativePathToken: nativePathToken ?? null,
              activeNativePathExpiresAtMs: nativePathToken
                ? nativePathExpiresAtMs
                : null,
            });
            noteLoadedModelForNewChat(
              {
                modelId,
                ggufVariant: loadResponse.gguf_variant ?? ggufVariant ?? null,
                loadId: loadedPath === modelId ? null : loadedPath,
                nativePathToken: nativePathToken ?? null,
                nativePathExpiresAtMs: nativePathToken ? nativePathExpiresAtMs : null,
              },
              pickedInChat,
            );
            noteLoadedModelReasoningMode(modelId, nextReasoningEnabled, true);
            syncModelCapabilities(modelId, loadResponse);
            const store = useChatRuntimeStore.getState();
            const p = recommendedValuesForPick(
              resolveQwenThinkingParams(modelId, nextReasoningEnabled, loadResponse.gguf_variant ?? ggufVariant),
              store.activePresetSource,
              store.presetEditedKeys,
            );
            if (p !== null && (loadResponse.supports_reasoning ?? false)) {
              store.setParams({ ...store.params, ...p }, {
                fromModelDefaults: true,
                ggufVariant: loadResponse.gguf_variant ?? ggufVariant ?? null,
                maxTokensCap: loadedContextCap,
              });
            }
            await readLoadedStatus(async () => {
              await refresh({ signal: abortCtrl.signal, adopting: loadResponse.native_load_id ?? modelId });
            }, pickedInChat);
            if (leftAccount()) return;
            postLoadRefresh.needed = Boolean(
              (loadResponse.is_gguf || isGguf || ggufVariant) &&
                !isExternalModelId(modelId),
            );
            const indexedLocalPick =
              typeof selection !== "string" && selection.source === "local";
            if (
              !isLora &&
              !(loadResponse.is_lora ?? false) &&
              !nativePathToken &&
              !isExternalModelId(modelId) &&
              (indexedLocalPick || !isLocalModelPath(modelId))
            ) {
              recordLastLocalModelLoad({
                id: modelId,
                kind:
                  loadResponse.is_gguf ||
                  isGguf ||
                  (ggufVariant && loadResponse.is_mlx !== true)
                    ? "gguf"
                    : "model",
                ggufVariant: ggufVariant ?? null,
              });
            }
          } catch (error) {
            if (leftAccount()) throw error;
            notifyLocalPromptQueueLoadFailed(lifecycleLease);
            if (abortCtrl.signal.aborted) throw error;
            // An unanswered load may still be running; only roll back an answered failure.
            if (
              previousWasUnloaded &&
              previousCheckpoint &&
              shouldRestorePreviousModel(error)
            ) {
              let rollbackNativePathLease: string | undefined;
              if (previousActiveNativePathToken) {
                try {
                  rollbackNativePathLease = (
                    await consumeNativePathToken(previousActiveNativePathToken, "load-model")
                  ).nativePathLease;
                } catch {
                  const guidance = "Could not reload the previous local model: please re-select the file.";
                  if (error instanceof LoadModelError) {
                    throw new LoadModelError(
                      [error.message, guidance].join("\n\n"),
                      error.status,
                      error.detail,
                    );
                  }
                  throw new Error(guidance);
                }
              }
              try {
                const rollbackResponse = await loadModel({
                  model_path: previousActiveLoadId || previousCheckpoint,
                  engine: rollbackState.loadedEngine,
                  engine_precision: rollbackState.loadedEnginePrecision,
                  engine_parallelism: rollbackState.loadedEngineParallelism,
                  ...rollbackState.loadedEngineLaunch,
                  nativePathLease: rollbackNativePathLease,
                  hf_token: hfToken,
                  max_seq_length: rollbackMaxSeqLength,
                  load_in_4bit:
                    rollbackState.loadedEngine === "auto" &&
                    rollbackConfig?.loadIn4bit !== false,
                  is_lora: previousIsLora,
                  open_chat_tokens: openChatTokens(useChatRuntimeStore.getState()),
                  gguf_variant: previousVariant,
                  trust_remote_code:
                    previousModelRequiresTrustRemoteCode || trustRemoteCode,
                  approved_remote_code_fingerprint:
                    approvedRemoteCodeFingerprints.get(previousCheckpoint) ?? null,
                  chat_template_override: templateOverrideForEngine(
                    rollbackState.loadedEngine,
                    rollbackState.loadedChatTemplateOverride,
                  ),
                  cache_type_kv: rollbackState.loadedKvCacheDtype,
                  mlx_kv_quant: rollbackState.loadedMlxKvQuantRequested,
                  mlx_int8_prefill: rollbackState.loadedMlxInt8PrefillRequested,
                  mlx_ane_prefill: rollbackState.loadedMlxAnePrefillRequested,
                  mlx_fast_verify: rollbackState.loadedMlxFastVerifyRequested,
                  mlx_preserve_dtype: rollbackState.loadedMlxPreserveDtype,
                  mlx_ple_offload: rollbackState.loadedMlxPleOffloadRequested,
                  mlx_expert_offload: rollbackState.loadedMlxExpertOffloadRequested,
                  ...npuLoadFields(rollbackState),
                  speculative_type:
                    rollbackState.loadedSpeculativeType,
                  spec_draft_n_max:
                    rollbackState.loadedSpecDraftNMax,
                  spec_draft_model: rollbackState.loadedSpecDraftModel,
                  n_parallel: rollbackState.loadedNParallel,
                  reasoning_budget:
                    rollbackState.loadedReasoningBudgetRequested ?? -1,
                  reasoning_budget_message:
                    rollbackState.loadedReasoningBudgetMessageRequested ?? "",
                  // omit unset fields: a null counts as set and would strip the previous server's extras
                  ...(rollbackState.loadedNBatch != null
                    ? { n_batch: rollbackState.loadedNBatch }
                    : {}),
                  ...(rollbackState.loadedNUbatch != null
                    ? { n_ubatch: rollbackState.loadedNUbatch }
                    : {}),
                  ...serverTuningLoadPayload({
                    loadMode: rollbackState.loadedLoadMode,
                    specDraftCacheDtype:
                      rollbackState.loadedSpecDraftCacheDtype,
                    ctxCheckpoints: rollbackState.loadedCtxCheckpoints,
                    cacheRam: rollbackState.loadedCacheRam,
                    engramPrecision: rollbackState.loadedEngramPrecision,
                  }),
                  // Explicit: the target is resident now, so an omitted field would inherit across models.
                  ...(rollbackState.loadedLlamaExtraArgs != null
                    ? { llama_extra_args: rollbackState.loadedLlamaExtraArgs }
                    : {}),
                  tensor_parallel: rollbackState.loadedTensorParallel ?? false,
                  disable_vision: rollbackState.loadedDisableVision ?? false,
                  gpu_memory_mode: rollbackState.loadedGpuMemoryMode ?? "auto",
                  gpu_layers: rollbackState.loadedGpuLayers ?? GPU_LAYERS_AUTO,
                  cpu_fallback: rollbackState.loadedCpuFallback,
                  n_cpu_moe: rollbackState.loadedNCpuMoe ?? 0,
                  alongside: keepModelsLoaded || touchesOnlySelected,
                  tensor_split: rollbackState.loadedSplitRatio ?? undefined,
                  gpu_ids: rollbackState.loadedGpuIds ?? undefined,
                  force_cancel_active: true,
                });
                rememberFileAccess(
                  rollbackResponse.native_load_id,
                  previousActiveNativePathToken,
                  previousActiveNativePathExpiresAtMs,
                );
                const rollbackSpeculativeType = normalizeSpeculativeType(
                  rollbackResponse.speculative_type,
                );
                useChatRuntimeStore.setState({
                  activeModelIsLocal: rollbackResponse.is_local_model ?? false,
                  activeLoadId: previousActiveLoadId ?? null,
                  activeNativePathToken: previousActiveNativePathToken ?? null,
                  activeNativePathExpiresAtMs: previousActiveNativePathToken
                    ? (previousActiveNativePathExpiresAtMs ?? null)
                    : null,
                  speculativeType: rollbackState.loadedSpeculativeType ?? null,
                  specDraftNMax: rollbackState.loadedSpecDraftNMax ?? null,
                  specDraftModel: rollbackState.loadedSpecDraftModel ?? null,
                  nParallel: previousNParallel,
                  loadedNParallel: rollbackState.loadedNParallel ?? null,
                  reasoningBudget: previousReasoningBudget,
                  loadedReasoningBudget:
                    rollbackResponse.reasoning_budget ?? -1,
                  reasoningBudgetMessage: previousReasoningBudgetMessage,
                  loadedReasoningBudgetMessage:
                    rollbackResponse.reasoning_budget_message ?? "",
                  loadedReasoningBudgetRequested:
                    rollbackResponse.requested_reasoning_budget ??
                    rollbackState.loadedReasoningBudgetRequested ??
                    -1,
                  loadedReasoningBudgetMessageRequested:
                    rollbackResponse.requested_reasoning_budget_message ??
                    rollbackState.loadedReasoningBudgetMessageRequested ??
                    "",
                  nBatch: previousNBatch,
                  loadedNBatch: rollbackState.loadedNBatch ?? null,
                  nUbatch: previousNUbatch,
                  loadedNUbatch: rollbackState.loadedNUbatch ?? null,
                  loadMode: previousServerTuning.loadMode ?? null,
                  loadedLoadMode: rollbackState.loadedLoadMode ?? null,
                  specDraftCacheDtype:
                    previousServerTuning.specDraftCacheDtype ?? null,
                  loadedSpecDraftCacheDtype:
                    rollbackState.loadedSpecDraftCacheDtype ?? null,
                  ctxCheckpoints: previousServerTuning.ctxCheckpoints ?? null,
                  loadedCtxCheckpoints:
                    rollbackState.loadedCtxCheckpoints ?? null,
                  cacheRam: previousServerTuning.cacheRam ?? null,
                  loadedCacheRam: rollbackState.loadedCacheRam ?? null,
                  engramPrecision: previousServerTuning.engramPrecision ?? null,
                  loadedEngramPrecision:
                    rollbackState.loadedEngramPrecision ?? null,
                  loadedSpeculativeType: rollbackSpeculativeType,
                  loadedSpecDraftNMax:
                    rollbackResponse.spec_draft_n_max ?? null,
                  loadedSpecDraftModel: rollbackResponse.spec_draft_model ?? null,
                  loadedKvCacheDtype: rollbackResponse.cache_type_kv ?? null,
                  loadedEffectiveKvCacheDtype: rollbackResponse.effective_cache_type_kv ?? rollbackResponse.cache_type_kv ?? null,
                  ...mlxRuntimeStateFrom(rollbackResponse),
                  mlxKvQuant: previousMlxKvQuant,
                  mlxInt8Prefill: previousMlxInt8Prefill,
                  mlxAnePrefill: previousMlxAnePrefill,
                  mlxFastVerify: previousMlxFastVerify,
                  mlxPleOffload: previousMlxPleOffload,
                  mlxExpertOffload: previousMlxExpertOffload,
                  loadedChatTemplateOverride:
                    rollbackState.loadedChatTemplateOverride,
                  ...loadedGpuMemoryFields(rollbackResponse),
                  tensorParallel: rollbackResponse.tensor_parallel ?? false,
                  loadedTensorParallel:
                    rollbackResponse.tensor_parallel ?? false,
                  loadedDisableVision:
                    rollbackResponse.disable_vision ?? false,
                  // stateBeforeUnload.disableVision holds the target's value by now.
                  disableVision: rollbackState.loadedDisableVision ?? false,
                  loadedVisionDisabledByUser:
                    rollbackResponse.vision_disabled_by_user ?? false,
                  loadedVisionNeedsGpu: rollbackResponse.vision_needs_gpu ?? false,
                  customContextLength:
                    rollbackState.loadedCustomContextLength,
                  loadedCustomContextLength:
                    rollbackState.loadedCustomContextLength,
                });
                await refresh({ adopting: rollbackResponse.native_load_id ?? undefined });
              } catch {
                // Rollback also failed; surface the original load error below.
              }
            }
            throw error;
          }
        }

        const isCachedLoad = downloadComplete;
        const toastTitle = keepsModel
          ? "Applying settings…"
          : isCachedLoad
            ? "Starting model…"
            : "Downloading model…";
        const modelLoadToastOptions = (description: ReturnType<typeof renderLoadDescription>) => ({
          description,
          duration: Infinity,
          closeButton: true,
          cancel: {
            label: "Cancel",
            onClick: cancelLoading,
          },
          classNames: MODEL_LOAD_TOAST_CLASSNAMES,
          onDismiss: (dismissedToast: { id: string | number }) => {
            if (loadToastIdRef.current !== dismissedToast.id) {
              return;
            }
            setLoadToastDismissedState(true);
          },
        });
        const toastId = toast(
          null,
          modelLoadToastOptions(
            renderLoadDescription(
              toastTitle,
              keepsModel ? "" : loadingDescription,
              isCachedLoad ? null : 0,
              isCachedLoad ? null : "Preparing download",
            ),
          ),
        );
        loadToastIdRef.current = toastId;

        let progressInterval: ReturnType<typeof setInterval> | null = null;
        const expectedBytes =
          typeof selection !== "string" ? selection.expectedBytes ?? 0 : 0;

        const dlSamples: TransferSample[] = [];
        const mmapSamples: TransferSample[] = [];

        function estimate(
          samples: TransferSample[],
          bytes: number,
          total: number,
        ): { rate: number; eta: number; stable: boolean } {
          if (typeof document !== "undefined" && document.hidden) {
            // Hidden tabs clamp this interval to ~1/min, which the estimator misreads as cadence.
            samples.length = 0;
            return { rate: 0, eta: 0, stable: false };
          }
          appendSample(samples, Date.now() / 1000, bytes);
          const stats = computeTransferStats(samples, total);
          return {
            rate: stats.stable ? stats.rateBytesPerSecond : 0,
            eta: stats.stable ? stats.etaSeconds : 0,
            stable: stats.stable,
          };
        }

        function composeProgressLabel(
          dlGb: number,
          totalGb: number,
          bytes: number,
          total: number,
          samples: TransferSample[],
        ): string {
          const base =
            totalGb > 0
              ? `${dlGb.toFixed(1)} of ${totalGb.toFixed(1)} GB`
              : `${dlGb.toFixed(1)} GB downloaded`;
          const est = estimate(samples, bytes, total);
          if (!est.stable) return base;
          const rateStr = formatRate(est.rate);
          const etaStr = total > 0 ? formatEta(est.eta) : "";
          return etaStr && etaStr !== "--"
            ? `${base} • ${rateStr} • ${etaStr} left`
            : `${base} • ${rateStr}`;
        }

  // A "cached" load can still re-download (#9094); only byte movement proves it.
        const watchForCacheMiss =
          !managedLoad && isDownloaded && !isLocal && nativePathToken == null && !isOllamaModelId(modelId);
        const cacheMissDescription = [
          currentCheckpoint ? switchingNote : null,
          extraLoadingDescription ?? null,
          CACHE_MISS_DOWNLOAD_DESCRIPTION,
        ]
          .filter(Boolean)
          .join(" ");
        let activeLoadingDescription = loadingDescription;
        let cacheMissWatch = EMPTY_CACHE_MISS_WATCH;
        let cacheMissDownload = false;
        let cacheMissByVariant = false;
        const readsVariant = () =>
          loadProgressReadsVariant({
            ggufVariant,
            expectedBytes,
            engramPrecision: progressEngramPrecision,
          });

        const pollDownload = async () => {
          if (abortCtrl.signal.aborted || !loadingModelRef.current) {
            if (progressInterval) clearInterval(progressInterval);
            return;
          }
          try {
            const progressModelIdsAtRequest = [...progressModelIds];
            const progressResponses =
              ggufVariant && readsVariant()
                ? [
                    await getGgufDownloadProgress(
                      modelId,
                      ggufVariant,
                      expectedBytes,
                      hfToken,
                      progressEngramPrecision,
                    ),
                  ]
                : await Promise.all(
                    progressModelIdsAtRequest.map((progressModelId) =>
                      getDownloadProgress(progressModelId, hfToken, mlxLoadProgress),
                    ),
                  );
            if (abortCtrl.signal.aborted || !loadingModelRef.current) return;
            if (
              progressModelIdsAtRequest.length !== progressModelIds.length ||
              progressModelIdsAtRequest.some(
                (progressModelId, index) =>
                  progressModelId !== progressModelIds[index],
              )
            ) {
              return;
            }
            const allDownloadsComplete = progressResponses.every(
              ({ progress }) => progress >= 1,
            );
            const firstProgress = progressResponses[0];
            if (!firstProgress) return;
            const prog =
              progressResponses.find(
                ({ progress }) => progress > 0 && progress < 1,
              ) ??
              progressResponses.find(
                ({ downloaded_bytes, expected_bytes, progress }) =>
                  downloaded_bytes > 0 &&
                  expected_bytes === 0 &&
                  progress === 0,
              ) ??
              progressResponses.find(({ progress }) => progress < 1) ??
              firstProgress;

            if (prog.progress > 0 && prog.progress < 1) {
              hasShownProgress = true;
              const dlGb = prog.downloaded_bytes / 1e9;
              const totalGb = prog.expected_bytes / 1e9;
              const pct = Math.round(prog.progress * 100);
              const progressLabel = composeProgressLabel(
                dlGb,
                totalGb,
                prog.downloaded_bytes,
                prog.expected_bytes,
                dlSamples,
              );
              if (loadToastDismissedRef.current) {
                setLoadProgress({
                  percent: pct,
                  label: progressLabel,
                  phase: "downloading",
                });
                return;
              }
              toast(null, {
                id: toastId,
                ...modelLoadToastOptions(
                  renderLoadDescription(
                    "Downloading model…",
                    activeLoadingDescription,
                    pct,
                    progressLabel,
                  ),
                ),
              });
            } else if (
              prog.downloaded_bytes > 0 &&
              prog.expected_bytes === 0 &&
              prog.progress === 0
            ) {
              hasShownProgress = true;
              const dlGb = prog.downloaded_bytes / 1e9;
              const est = estimate(dlSamples, prog.downloaded_bytes, 0);
              const rateSuffix =
                est.stable ? ` • ${formatRate(est.rate)}` : "";
              const unknownTotalLabel = `${dlGb.toFixed(1)} GB downloaded${rateSuffix}`;
              if (loadToastDismissedRef.current) {
                setLoadProgress({
                  percent: null,
                  label: unknownTotalLabel,
                  phase: "downloading",
                });
              } else {
                toast(null, {
                  id: toastId,
                  ...modelLoadToastOptions(
                    renderLoadDescription(
                      "Downloading model…",
                      activeLoadingDescription,
                      null,
                      unknownTotalLabel,
                    ),
                  ),
                });
              }
            } else if (
              allDownloadsComplete &&
              (hasShownProgress ||
                progressModelIds.some(
                  (progressModelId) => progressModelId !== modelId,
                ))
            ) {
              downloadComplete = true;
              if (loadToastDismissedRef.current) {
                setLoadProgress({
                  percent: 100,
                  label: "Download complete",
                  phase: "starting",
                });
              } else {
                toast(null, {
                  id: toastId,
                  ...modelLoadToastOptions(
                    renderLoadDescription(
                      "Starting model…",
                      hasShownProgress
                        ? "Download complete. Loading the model into memory."
                        : loadingDescription,
                      hasShownProgress ? 100 : null,
                      hasShownProgress ? "Download complete" : null,
                    ),
                  ),
                });
              }
            }
          } catch {
            // Ignore polling errors; keep polling.
          }
        };

        const engineLoad = requestedEngine !== "auto";
        const engineDlSamples: TransferSample[] = [];
        let shownDownloadFile: string | null = null;
        const showEngineDownload = (
          prog: Awaited<ReturnType<typeof getLoadProgress>>,
        ): boolean => {
          if (prog.phase !== "downloading") return false;
          const file = prog.file || null;
          if (prog.bytes_total <= 0 && !file) return false;
          hasShownProgress = true;
          if (file !== shownDownloadFile) {
            shownDownloadFile = file;
            engineDlSamples.length = 0;
          }
          const sized = prog.bytes_total > 0;
          const pct = sized ? Math.min(99, Math.round(prog.fraction * 100)) : null;
          const label = sized
            ? composeProgressLabel(
                prog.bytes_loaded / 1e9,
                prog.bytes_total / 1e9,
                prog.bytes_loaded,
                prog.bytes_total,
                engineDlSamples,
              )
            : `Downloading ${file}`;
          if (loadToastDismissedRef.current) {
            setLoadProgress({ percent: pct, label, phase: "downloading" });
            return true;
          }
          toast(null, {
            id: toastId,
            ...modelLoadToastOptions(
              renderLoadDescription(
                !file
                  ? "Downloading model…"
                  : /mmproj/i.test(file)
                    ? "Downloading projector…"
                    : "Downloading drafter…",
                file
                  ? `This load also needs ${file}.`
                  : "The inference engine downloads its own copy of the model on the first load.",
                pct,
                label,
              ),
            ),
          });
          return true;
        };
        const pollEngineDownload = async (): Promise<boolean> => {
          try {
            const prog = await getLoadProgress();
            if (abortCtrl.signal.aborted || !loadingModelRef.current) return true;
            if (!prog) return false;
            if (prog.phase === "loading_weights" || prog.phase === "warming_up") {
              downloadComplete = true;
              return false;
            }
            return showEngineDownload(prog);
          } catch {
            return false;
          }
        };

        const showStarting = (label: string) => {
          if (loadToastDismissedRef.current) {
            setLoadProgress({ percent: null, label, phase: "starting" });
          } else {
            toast(null, { id: toastId, ...modelLoadToastOptions(renderLoadDescription("Starting model…", label)) });
          }
        };

        let shownPrelaunchWarning: string | null = null;
        let shownCheck = false;
        const pollLoad = async () => {
          if (abortCtrl.signal.aborted || !loadingModelRef.current) {
            if (progressInterval) clearInterval(progressInterval);
            return;
          }
          try {
            const prog = await getLoadProgress();
            if (abortCtrl.signal.aborted || !loadingModelRef.current) return;
            if (shownDownloadFile && prog?.phase !== "downloading") {
              shownDownloadFile = null;
              showStarting("Download complete. Loading the model into memory.");
            }
            if (prog?.warning && prog.warning !== shownPrelaunchWarning) {
              shownPrelaunchWarning = prog.warning;
              showLoadWarning(prog.warning, "Loading with a warning");
            }
            if (!prog || prog.phase == null) return;
            // On a reload this can be the previous model: keep polling.
            if (prog.phase === "ready") return;
            if (showEngineDownload(prog)) return;
            if ((managedLoad || engineSwitched || engineLoad) && prog.bytes_total <= 0) {
              const label = prog.phase === "warming_up"
                ? "Warming up inference kernels. The first load can take several minutes."
                : prog.phase === "loading_weights"
                  ? "Loading model weights into GPU memory."
                  : "Starting the inference engine and preparing model files.";
              if (loadToastDismissedRef.current) {
                setLoadProgress({ percent: 0, label, phase: "starting" });
              } else {
                toast(null, { id: toastId, ...modelLoadToastOptions(renderLoadDescription("Starting model...", label)) });
              }
              return;
            }
            if (prog.phase === "fit") {
              mmapSamples.length = 0;
              showStarting("Finding a GPU layer split that fits in memory.");
              return;
            }
            if (prog.bytes_total <= 0) return;
            const loadedGb = prog.bytes_loaded / 1e9;
            const totalGb = prog.bytes_total / 1e9;
            const pct = Math.min(99, Math.round(prog.fraction * 100));
            const checking = prog.phase === "check";
            if (checking !== shownCheck) {
              shownCheck = checking;
              mmapSamples.length = 0;
            }
            const est = estimate(mmapSamples, prog.bytes_loaded, prog.bytes_total);
            const base = `${loadedGb.toFixed(1)} of ${totalGb.toFixed(1)} GB ${checking ? "checked" : "loaded"}`;
            const label = est.stable
              ? `${base} • ${formatRate(est.rate)}${
                  formatEta(est.eta) !== "--" ? ` • ${formatEta(est.eta)} left` : ""
                }`
              : base;
            if (loadToastDismissedRef.current) {
              setLoadProgress({
                percent: pct,
                label,
                phase: "starting",
              });
              return;
            }
            toast(null, {
              id: toastId,
              ...modelLoadToastOptions(
                renderLoadDescription(
                  checking ? "Checking the model file…" : "Starting model…",
                  checking
                    ? "Checking the model file for damage. This happens once per file."
                    : "Loading model weights.",
                  pct,
                  label,
                ),
              ),
            });
          } catch {
            // Ignore polling errors.
          }
        };

        const cacheMissDownloadStarted = async (): Promise<boolean> => {
          try {
            const byVariant = Boolean(ggufVariant) && readsVariant();
            if (byVariant !== cacheMissByVariant) {
              cacheMissByVariant = byVariant;
              cacheMissWatch = EMPTY_CACHE_MISS_WATCH;
            }
            const reading =
              byVariant && ggufVariant
                ? await getGgufDownloadProgress(
                    modelId,
                    ggufVariant,
                    expectedBytes,
                    hfToken,
                    progressEngramPrecision,
                  )
                : await getDownloadProgress(modelId, hfToken);
            if (abortCtrl.signal.aborted || !loadingModelRef.current) return false;
            const verdict = watchCacheMissDownload(cacheMissWatch, reading);
            cacheMissWatch = verdict.watch;
            if (!verdict.started) return false;
            cacheMissDownload = true;
            hasShownProgress = true;
            downloadComplete = false;
            activeLoadingDescription = cacheMissDescription;
            setLoadProgress({
              percent: verdict.percent,
              label: "Downloading the rest of the model",
              phase: "downloading",
            });
            return true;
          } catch {
            return false;
          }
        };

        const pollProgress = async () => {
          if (leftAccount()) return;
          if (!downloadComplete && engineLoad && (await pollEngineDownload())) return;
          if (!downloadComplete) {
            await pollDownload();
            return;
          }
          if (watchForCacheMiss && !cacheMissDownload && (await cacheMissDownloadStarted())) {
            await pollDownload();
            return;
          }
          await pollLoad();
        };

        let hasShownProgress = false;
        setTimeout(pollProgress, 500);
        progressInterval = setInterval(pollProgress, 2000);

        try {
          await performLoad();
          if (leftAccount()) return;
          if (abortCtrl.signal.aborted) return;
          const notice = loadFallbackNotice(
            keepsModel ? "Settings applied" : `${toastDisplayName} loaded`,
            cpuFallbackReason,
            mmprojFallbackReason,
            offloadWarning(offloadCounts),
            expertSpillNote(offloadCounts),
          );
          const loadedTitle = notice.title;
          const loadedDescription = notice.description;
          const showLoadedToast = notice.degraded ? toast.warning : toast.success;
          dismissLoadFailureToasts();
          if (loadToastDismissedRef.current) {
            showLoadedToast(loadedTitle, {
              description: loadedDescription,
              closeButton: true,
              duration: 8000,
            });
          } else {
            showLoadedToast(loadedTitle, {
              id: toastId,
              description: loadedDescription,
              cancel: undefined,
              closeButton: true,
              duration: 8000,
              onDismiss: undefined,
            });
          }
        } catch (err) {
          if (!abortCtrl.signal.aborted && !leftAccount()) {
            const message =
              err instanceof Error ? err.message : "Failed to load model";
            const { summary, detail } = loadFailureToastParts(message);
            const managedLogsAction =
              err instanceof LoadModelError
                ? managedEngineFailureLogsAction(err.detail)
                : undefined;
            const runnerLogPath = failureLogPath(message);
            const logsAction = runnerLogPath
              ? viewLogsAction(
                  loadFailureLogFamily(isGguf, isDiffusion, runnerLogPath),
                  runnerLogPath,
                )
              : undefined;
            const refusal = isMultiModelRefusal(null, refusalHeadersOf(err), message);
            const title = refusal ? MULTI_MODEL_REFUSAL_TITLE : summary;
            const description = refusal ? message : detail || undefined;
            const action = refusal
              ? modelMemorySettingsAction()
              : (managedLogsAction ?? engineSettingsAction(message) ?? logsAction);
            if (loadToastDismissedRef.current) {
              trackLoadFailureToast(toast.error(title, {
                description,
                action,
                duration: LOAD_FAILURE_TOAST_DURATION,
              }));
            } else {
              trackLoadFailureToast(toast.error(title, {
                id: toastId,
                description,
                action,
                cancel: undefined,
                classNames: undefined,
                closeButton: true,
                duration: LOAD_FAILURE_TOAST_DURATION,
                onDismiss: undefined,
              }));
            }
          }
          throw err;
        } finally {
          if (progressInterval) clearInterval(progressInterval);
          resetLoadingUiForRun(loadRun);
          if (postLoadRefresh.needed && !abortCtrl.signal.aborted && !leftAccount()) {
            void refreshContextUsage({ afterModelLoad: true });
          }
        }
      } catch (error) {
        // A superseded run must not restore over the replacement, which owns restoration.
        if (leftAccount()) {
          resetLoadingUiForRun(loadRun);
          return;
        }
        if (modelSelectionIntentEpoch === loadIntentId) restorePreviousConfig();
        if (abortCtrl.signal.aborted) return;
        resetLoadingUiForRun(loadRun);
        const message =
          error instanceof Error ? error.message : "Failed to load model";
        setModelsError(message);
        setLastModelLoadError(message);
        if (!isExternalModelId(modelId) && !nativePathToken) {
          const pickedSource =
            typeof selection === "string" ? undefined : selection.source;
          setFailedModelLoad({
            id: modelId,
            displayName: model?.name || lora?.name,
            meta: {
              source:
                pickedSource === "hub" ||
                pickedSource === "lora" ||
                pickedSource === "exported" ||
                pickedSource === "local"
                  ? pickedSource
                  : isLora
                    ? "lora"
                    : isLocal
                      ? "local"
                      : "hub",
              isLora,
              loadId: loadPath === modelId ? undefined : loadPath,
              ggufVariant,
              isGguf,
              isDiffusion,
              isDownloaded: isDownloaded || isLocal,
            },
          });
        }
        if (throwOnError) {
          throw error instanceof Error ? error : new Error(message);
        }
      } finally {
        // Last act of this run's coroutine: unblocks a cancellation holding the slot.
        markLoadRunSettled();
      }
    },
    [
      account,
      cancelLoading,
      checkpoint,
      loras,
      models,
      refresh,
      renderLoadDescription,
      resetLoadingUiForRun,
      setLoadToastDismissedState,
      setModelsError,
      setLastModelLoadError,
      setFailedModelLoad,
      setParams,
    ],
  );

  const loadNpuModel = useCallback(
    async (
      modelPath: string,
      reload?: { forceReload?: boolean; config?: PerModelConfig },
    ) => {
      const store = useChatRuntimeStore.getState();
      const pickedInChat = store.chatOwnsModel;
      if (
        !reload?.forceReload &&
        store.params.checkpoint === modelPath &&
        store.residentCheckpoint === modelPath
      ) {
        return;
      }
      const config = reload?.config ?? resolveInitialConfig(modelPath).config;
      const contextLength = savedContextPin(config);
      if (loadingModelRef.current ?? store.loadingModelPick) {
        toast.info("Another model is already loading", {
          description: "Wait for it to finish or cancel it first.",
        });
        return;
      }
      const lease = store.beginModelLoading("preparing");
      if (lease === null) {
        toast.info("A model is loading", {
          description: "Wait for it to finish or cancel it first.",
        });
        return;
      }
      loadLifecycleLeaseRef.current = lease;
      const loadIntentId = ++modelSelectionIntentEpoch;
      const displayName =
        npuDisplayNameNow(modelPath) ??
        modelDisplayName(modelPath.slice(modelPath.indexOf(":") + 1));
      const previous = useChatRuntimeStore.getState();
      const previousCheckpoint = previous.params.checkpoint;
      const previousGgufVariant = previous.activeGgufVariant;
      const abortCtrl = new AbortController();
      const signal = abortCtrl.signal;
      let markLoadRunSettled = () => {};
      const settledPromise = new Promise<void>((resolve) => {
        markLoadRunSettled = resolve;
      });
      const loadRun: ActiveModelLoadRun = {
        attemptId: loadIntentId,
        intentId: loadIntentId,
        abortController: abortCtrl,
        requestId: createNavigationNonce(),
        loadAttemptPath: null,
        cancelPromise: null,
        rollbackCheckpoint: previousCheckpoint,
        rollbackVariant: previousGgufVariant ?? null,
        rollbackLoadId: previous.activeLoadId ?? null,
        rollbackNativePathToken: previous.activeNativePathToken ?? null,
        rollbackNativePathExpiresAtMs:
          previous.activeNativePathExpiresAtMs ?? null,
        rollbackLoadedState: previous,
        residentModelUnloaded: false,
        downloadKeepsResident: false,
        forceCancelActive: false,
        settledPromise,
        markSettled: markLoadRunSettled,
      };
      activeLoadRunRef.current = loadRun;
      let toastId: string | number | undefined;
      try {
        const stopDecision = await confirmStopRunningChatsIfNeeded(
          "Loading a different model",
        );
        if (!stopDecision.proceed || signal.aborted) return;
        loadAbortRef.current = abortCtrl;
        const loadInfo = {
          id: modelPath,
          displayName,
          isDownloaded: true,
          isCachedLora: false,
          ggufVariant: null,
          nativePathToken: null,
        };
        setModelsError(null);
        setLastModelLoadError(null);
        setFailedModelLoad(null);
        setLoadingModel(loadInfo);
        loadingModelRef.current = loadInfo;
        useChatRuntimeStore.getState().setLoadingModelPick(pickOf(loadInfo));
        setLoadProgress({ percent: null, label: null, phase: "starting" });
        toastId = toast.loading(`Loading ${displayName} on the NPU`);
        loadToastIdRef.current = toastId;
        loadRun.forceCancelActive = stopDecision.forceCancelActive;
        loadRun.loadAttemptPath = modelPath;
        cancelPreStreamRunReservations(stopDecision.preStreamRunTokens);
        requestLocalPromptQueueStop(stopDecision.promptQueueThreadIds);
        await loadModel({
          model_path: modelPath,
          hf_token: null,
          max_seq_length: contextLength ?? 0,
          ...npuLoadFields(config),
          load_in_4bit: false,
          is_lora: false,
          force_reload: reload?.forceReload === true,
          force_cancel_active: stopDecision.forceCancelActive,
          load_request_id: loadRun.requestId,
          alongside: useChatRuntimeStore.getState().keepModelsLoaded,
        });
        if (signal.aborted) return;
        const status = await getInferenceStatus();
        if (signal.aborted) return;
        useChatRuntimeStore.getState().setCheckpoint(modelPath, null, { pickedInChat });
        applyActiveModelStatusToStore(status, {
          previousCheckpoint,
          previousGgufVariant,
          seedLoadParams: true,
        });
        syncModelCapabilities(modelPath, status);
        void refreshContextUsage({ afterModelLoad: true });
        dismissLoadFailureToasts();
        toast.success(`${displayName} loaded on the NPU`, {
          id: toastId,
          closeButton: true,
          duration: 4000,
        });
      } catch (error) {
        if (signal.aborted) return;
        const message =
          error instanceof Error ? error.message : "Failed to load model";
        setModelsError(message);
        setLastModelLoadError(message);
        trackLoadFailureToast(modelErrorToast(message, {
          id: toastId,
          closeButton: true,
          duration: LOAD_FAILURE_TOAST_DURATION,
        }));
        await syncInferenceStatusToStore().catch(() => {});
      } finally {
        resetLoadingUiForRun(loadRun);
        markLoadRunSettled();
      }
    },
    [
      resetLoadingUiForRun,
      setFailedModelLoad,
      setLastModelLoadError,
      setModelsError,
    ],
  );

  const pickModel = useCallback<typeof selectModel>(
    (selection) =>
      trackLocalPick(
        typeof selection === "string" ? { id: selection } : selection,
        () => selectModel(selection),
        false,
        account?.active,
      ),
    [account, selectModel],
  );
  const pickNpuModel = useCallback<typeof loadNpuModel>(
    (modelPath, reload) => trackLocalPick({ id: modelPath }, () => loadNpuModel(modelPath, reload)),
    [loadNpuModel],
  );

  const ejectModel = useCallback(async (
    modelId?: string,
    confirmed?: StopRunningChatsDecision,
  ): Promise<boolean> => {
    if (modelId && modelId !== checkpoint) {
      const toastId = toast.loading("Unloading model");
      try {
        if (!(await unloadKeptModel(modelId))) {
          toast.dismiss(toastId);
          return false;
        }
        await refresh();
        toast.success("Model unloaded", { id: toastId, duration: 1200 });
        return true;
      } catch (err) {
        toast.error(
          err instanceof Error ? err.message : "Failed to unload model",
          { id: toastId },
        );
        return false;
      }
    }
    if (!checkpoint) {
      return false;
    }
    const bailIfLoading = (): boolean => {
      const runtime = useChatRuntimeStore.getState();
      if (!runtime.modelLoading && !runtime.loadingModelPick) return false;
      if (chatModelLifecycleGate.currentPhase() === "unloading") {
        toast.info("Wait for the model to finish unloading.");
        return true;
      }
      toast.info("A model is loading", {
        description: "Wait for it to finish or cancel it first.",
      });
      return true;
    };
    if (bailIfLoading()) return false;
    setModelsError(null);
    if (isExternalModelId(checkpoint)) {
      clearCheckpoint();
      await refresh();
      return true;
    }
    let lifecycleLease: ModelLifecycleLease | null = null;
    try {
      // Hold the lifecycle lease through confirmation
      lifecycleLease = useChatRuntimeStore
        .getState()
        .beginModelLoading("unloading");
      if (lifecycleLease === null) {
        return false;
      }
      const toastId = toast.loading("Unloading model", {
        description: "Checking for running chats.",
      });
      // Resolved once: a refresh during the confirmation can move the selection.
      const target = servedSelection();
      // Eject stops chats too but leaves no model loaded, so word it as an unload.
      const scope =
        !confirmed && useChatRuntimeStore.getState().loadedModels.length > 1
          ? target
          : undefined;
      const stopDecision =
        confirmed ??
        (await confirmStopRunningChatsIfNeeded(
          "Unloading the model",
          "unload",
          scope,
        ));
      if (!stopDecision.proceed) {
        toast.dismiss(toastId);
        return false;
      }

      async function performUnload(): Promise<void> {
        stopQueuedRuns(stopDecision, Boolean(scope));
        await unloadModel({
          model_path: target,
          force_cancel_active: stopDecision.forceCancelActive,
        });
        if (!scope) {
          requestLocalPromptQueueStop();
        }
        clearCheckpoint();
        await refresh();
      }

      const unloadPromise = performUnload();
      toast.promise(unloadPromise, {
        id: toastId,
        loading: "Unloading model",
        success: { message: "Model unloaded", duration: 1200 },
        error: (err) =>
          err instanceof Error ? err.message : "Failed to unload model",
        description: "Releases VRAM and resets inference state.",
      });
      await unloadPromise;
      return true;
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Failed to unload model";
      setModelsError(message);
      return false;
    } finally {
      if (lifecycleLease !== null) {
        useChatRuntimeStore.getState().endModelLoading(lifecycleLease);
      }
    }
  }, [checkpoint, clearCheckpoint, refresh, setModelsError]);

  const ejectAllModels = useCallback(async (): Promise<boolean> => {
    const selected = servedSelection();
    const others = useChatRuntimeStore
      .getState()
      .loadedModels.map((m) => m.checkpoint ?? m.id)
      .filter((id) => id !== selected);
    const selectedLocal =
      Boolean(checkpoint) && !isExternalModelId(checkpoint);
    const decision = await confirmStopRunningChatsIfNeeded(
      "Unloading every model",
      "unload",
    );
    if (!decision.proceed) return false;
    // Before any unload, so a queued send cannot hold a kept model or load one back.
    stopQueuedRuns(decision, false);
    // Others first: the selected model's eject refreshes, which would adopt one still loaded.
    const results = await Promise.allSettled(
      others.map((id) =>
        unloadModel({ model_path: id, force_cancel_active: decision.forceCancelActive }),
      ),
    );
    if (selectedLocal && !(await ejectModel(undefined, decision))) return false;
    await refresh();
    const failed = results.find(
      (result): result is PromiseRejectedResult => result.status === "rejected",
    );
    if (failed) {
      setModelsError(
        failed.reason instanceof Error
          ? failed.reason.message
          : "Failed to unload every model",
      );
      return false;
    }
    return true;
  }, [checkpoint, ejectModel, refresh, setModelsError]);

  return {
    refresh,
    selectModel: pickModel,
    loadNpuModel: pickNpuModel,
    ejectModel,
    ejectAllModels,
    cancelLoading,
    cancelLoadingForReplacement,
    invalidatePendingModelSelection,
    discardExternalReplacement,
    restoreConfigForExternalReplacement,
    isModelSelectionIntentCurrent,
    readModelLoadEpochs,
    loadingModel,
    loadProgress,
    loadToastDismissed,
  };
}
