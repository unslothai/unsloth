// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SAVED_SAMPLING_KEYS, type SavedSampling } from "../lib/sampling-memory";
import { knownSavedSampling, noteSavedSampling } from "../lib/saved-sampling-models";
import { authFetch } from "@/features/auth";
import {
  type InferenceEngineId,
  isManagedEngineId,
} from "../../../lib/managed-engine.ts";
import { getFullAccessAllowed } from "@/features/auth/login-client";
import { AUTH_SESSION_CLEARED_EVENT, AUTH_SESSION_STORED_EVENT } from "@/features/auth/session-events";
import {
  hasChatFullAccess,
  revokeChatFullAccess,
  withChatFullAccess,
  type ChatFullAccessGrant,
  type ChatFullAccessGrants,
} from "../utils/chat-full-access.ts";
import type { VoiceOrbState } from "@/features/chat/voice/orb-state";
import type { VoiceMode } from "../voice/voice-loop-bridge";
import {
  VOICE_DEFAULT_STT_MODEL,
  migrateVoiceTtsModel,
} from "@/features/chat/voice/voice-models";
import { VOICE_DEFAULT_VAD_MODEL } from "@/features/chat/voice/vad-client";
import { forgetThreadReads } from "../api/thread-read-cache.ts";
import type { ImageDisclosure } from "../api/mcp-image";
import type { PaidPicture } from "../paid-picture";
import { onMcpDataCleared } from "../api/mcp-server-mutation-tracker";
import type { LocalPick } from "../utils/local-pick";
import type { NetworkRequest } from "../utils/network-request";
import type { SandboxPaths } from "../utils/sandbox-paths";
import type { ComputerUseAsk } from "../../computer-use/summary";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the hub index pulls in React.
import { shareRows } from "@/features/hub/inventory/share-rows";
import {
  mirrorHfTokenInto,
  useHfTokenStore,
} from "@/features/hub/stores/hf-token-store";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the model-picker index pulls in chat.
import {
  pinnedReasoningEffort,
  useModelReasoningEffortStore,
} from "@/features/model-picker/components/model-selector/model-reasoning-effort";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the npu index pulls in React.
import { isNpuModelId } from "@/features/npu/api";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the model-picker index pulls in chat.
import {
  localReasoningEffort,
  persistLocalReasoningEffort,
  persistReasoningEnabled,
  pinnedReasoningEnabled,
  reasoningDefaultOnLoad,
} from "@/features/model-picker/components/model-selector/reasoning-enabled-pin";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the model-picker index pulls in chat.
import type { ModelSelectorChangeMeta } from "@/features/model-picker/components/model-selector/types";
import {
  loadedContextFields,
  type MlxKvQuant,
  type MlxOffload,
  type NpuPowerMode,
} from "@/features/model-picker/model-config/per-model-config";
import {
  cachedPinnableGpuIndexKind,
  reconcileCachedGpuSelection,
  type ReconciledGpuSelection,
  type GpuIndexKind,
} from "@/hooks/use-gpu-info";
import { toast } from "@/lib/toast";
import { DRAFT_N_MAX_SPEC_TYPES } from "@/lib/speculative-modes";
import { create, type StateCreator } from "zustand";
import { useCreateImageStore } from "./create-image-store";
import { getChatSettings } from "../api/chat-settings-api";
import {
  type CpuFallbackReason,
  GPU_LAYERS_AUTO,
  isCpuFallbackReason,
  recoverDroppedDiffusionSplit,
  shouldHydrateGpuPlacementControls,
} from "../lib/gpu-placement";
import {
  externalModelSupportsStudioTools,
  isExternalModelId,
  parseExternalModelId,
  providerModelSupportsStudioTools,
} from "../external-providers";
import { isOllamaManifestRef, otherQuantDefaults, resolveQwenThinkingParams } from "../utils/qwen-sampling-table";
import { type RagSource, parseRagSource } from "../utils/rag-source";
import {
  type ChatPresetSource,
  type Preset,
  type RecommendedSamplingKey,
  RECOMMENDED_SAMPLING_KEYS,
  type PresetOwnedParams,
  editedSamplingKey,
  getPresetOwnedParams,
  isSamePresetConfig,
  isRecommendedSamplingKey,
  getPresetSource,
  recommendedValuesForPick,
} from "../presets/preset-policy";
import {
  modelIdsMatch,
  normalizeModelIdentity,
  servedCheckpoint,
  withoutNamedQuant,
} from "../../hub/lib/model-identity";
import { normalizePresetLoadConfig } from "../presets/preset-load-config";
import {
  CHAT_PROJECT_ATTACHMENT_TARGET_KEY,
  DEFAULT_PROJECT_ATTACHMENT_TARGET,
  normalizeProjectAttachmentTarget,
  type ProjectAttachmentTarget,
} from "../utils/project-attachment-target";
import {
  type ExternalReasoningCapabilities,
  externalMaxOutputTokensAtWindow,
  externalMaxTokensUnboundedAtMax,
  externalReasoningTakesEffort,
  externalServedWindowPending,
  getExternalMaxOutputTokens,
  kimiSearchExcludesThinking,
  providerHostsCodeExecution,
  resolveExternalReasoningEffort,
  type RuntimeReasoningFields,
  thinkingIsOff,
} from "../provider-capabilities";
import {
  PERSISTED_INFERENCE_PARAM_KEYS,
  REMEMBERED_INFERENCE_PARAM_KEYS,
  REMEMBERED_MAX_TOKENS_MAX,
  type PersistedInferenceParamKey,
  getRememberedParamsPatch,
  getReplayedParams,
  pickRememberedChanges,
  pickRememberedParams,
  recordMaxTokensAsMax,
  setInferenceParam,
} from "../lib/per-model-params";
import {
  type ChatLoraSummary,
  type ChatModelRow,
  DEFAULT_INFERENCE_PARAMS,
  type InferenceParams,
} from "../types/runtime";
import {
  loadChatSettingsWithLegacyImport,
  normalizeSavedChatSettings,
  sanitizeChatSettings,
  savePersistedChatSettingsPatch,
  savePersistedChatSettingsPatchIfCurrent,
} from "../utils/chat-settings-storage";
import {
  loadShadowOwnsMirroredSetting,
  normalizeResearchMcpSources,
  MAX_RESEARCH_MODEL_TIMEOUT_SECONDS,
  MIN_FINITE_RESEARCH_MODEL_TIMEOUT_SECONDS,
  normalizeStoredPermissionMode,
  normalizeStoredRagAutoInject,
} from "../utils/mirrored-chat-settings";
import { retryablePatchAfterFailure } from "../utils/settings-retry";
import {
  isPresenceBumpQwen,
  migrateLegacyQwenDefaults,
  type QwenDefaultsMigration,
} from "../utils/qwen-defaults-migration";
import {
  DEFAULT_AUTO_COMPACT_ENABLED,
  normalizeAutoCompactPercent,
} from "../utils/auto-compaction";
import { DEFAULT_KEEP_RUNNING_WHEN_TAB_CLOSED } from "../utils/keep-running-when-tab-closed";
import { preserveThinkingDefaultFromLoad } from "../lib/resolve-preserve-thinking-default";
import {
  MAX_CHAT_MCP_SERVERS,
  boundedMcpServerIds,
  THREAD_SAMPLING_EDIT_MARKERS,
  THREAD_SCOPED_PARAM_KEYS,
  THREAD_SCOPED_SETTING_KEYS,
  type ThreadScopedSettingKey,
  type ThreadScopedSettings,
  hasThreadScopedSettings,
  isThreadOwnedSettingKey,
  isThreadEditMarker,
  isThreadScopedParamKey,
  normalizeSavedThreadScopedSettings,
  sanitizeThreadScopedSettings,
} from "../utils/thread-scoped-settings";
import {
  chatEditedSamplingKeys,
  setChatEditedSamplingKeys,
} from "../utils/chat-edited-sampling-keys";
import {
  chatModelLifecycleGate,
  type ModelLifecycleLease,
  type ModelLifecyclePhase,
} from "../utils/model-lifecycle-gate";
import type { QueuedChatRunSettings } from "../utils/queued-chat-run-settings";
import { shouldAdvanceQueuedSettingsEpoch } from "../utils/queued-settings-epoch";
import { prefillLabelShown, withPrefillFit } from "../lib/generation-progress";
import {
  ALWAYS_ALLOW_PREFIX,
  loadAlwaysAllowed,
  forgetAlwaysAllowed,
  rememberTool,
} from "../utils/always-allow-storage";
import { adoptFirstTurnConfirmations } from "../utils/adopt-first-turn-confirmations";
import type { MmprojFallbackReason } from "../types/api";
import type {
  ResearchMcpSource,
  ResearchWebsitePolicy,
} from "../types/research";
import {
  CHAT_GPU_MEMORY_MODE_KEY,
  CHAT_SPECULATIVE_TYPE_KEY,
} from "./chat-runtime-keys";
import { useExternalProvidersStore } from "./external-providers-store";
import { ensureServedWindow } from "../served-window-refresh";
import {
  type ServedWindowChange,
  servedWindowBaseUrl,
  servedWindowFor,
  subscribeServedWindows,
} from "../served-windows";
import {
  DEFAULT_ENGINE_LAUNCH_FIELDS,
  type EngineLaunchFields,
} from "../lib/engine-launch-fields";

export {
  CHAT_GPU_MEMORY_MODE_KEY,
  CHAT_SPECULATIVE_TYPE_KEY,
} from "./chat-runtime-keys";

export const CHAT_REASONING_ENABLED_KEY = "unsloth_chat_reasoning_enabled";
export const CHAT_TOOLS_ENABLED_KEY = "unsloth_chat_tools_enabled";
export const CHAT_CODE_TOOLS_ENABLED_KEY = "unsloth_chat_code_tools_enabled";
export const CHAT_DEEP_RESEARCH_ENABLED_KEY =
  "unsloth_chat_deep_research_enabled";
export const CHAT_DEEP_RESEARCH_WEBSITE_POLICY_KEY =
  "unsloth_chat_deep_research_website_policy";
export const CHAT_DEEP_RESEARCH_MODEL_TIMEOUT_KEY =
  "unsloth_chat_deep_research_model_timeout";
export const CHAT_DEEP_RESEARCH_MCP_SOURCES_KEY =
  "unsloth_chat_deep_research_mcp_sources";
export { MAX_RESEARCH_MCP_SOURCES } from "../utils/mirrored-chat-settings";
export const CHAT_COLLAPSE_HTML_ARTIFACTS_KEY =
  "unsloth_chat_collapse_html_artifacts";
export const CHAT_ALLOW_ARTIFACT_NETWORK_ACCESS_KEY =
  "unsloth_chat_allow_artifact_network_access";
export const CHAT_SEARCH_IMAGES_KEY = "unsloth_chat_search_images";
export const CHAT_MCP_ENABLED_KEY = "unsloth_chat_mcp_enabled";
const CHAT_MCP_SERVER_IDS_KEY = "unsloth_chat_mcp_server_ids";
export const UNLIMITED_TOOL_CALLS = 9999;
export const DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE = UNLIMITED_TOOL_CALLS;
const MAX_TOOL_CALLS_BEFORE_MCP_KEY = "unsloth_max_tool_calls_before_mcp";
const MAX_TOOL_CALLS_PICKED_WITH_MCP_KEY =
  "unsloth_max_tool_calls_picked_with_mcp";
export const CHAT_CONFIRM_TOOL_CALLS_KEY = "unsloth_chat_confirm_tool_calls";
export const CHAT_EXPAND_QUANTIZATIONS_KEY =
  "unsloth_chat_expand_quantizations";
export const CHAT_SHOW_ALL_QUANTIZATIONS_KEY =
  "unsloth_chat_show_all_quantizations";
export const CHAT_SHOW_MEMORY_BAR_KEY = "unsloth_chat_show_memory_bar";
export const PICKER_EXPAND_LOADED_KEY = "unsloth_composer_picker_expand_loaded";
export const PICKER_MONOCHROME_ICONS_KEY =
  "unsloth_composer_picker_monochrome_icons";
export const MODELS_FIT_ON_DEVICE_ONLY_KEY =
  "unsloth_models_fit_on_device_only";
export const CHAT_PERMISSION_MODE_KEY = "unsloth_chat_permission_mode";
/** Browser-only: the server mirror never holds "full". */
export const CHAT_FULL_ACCESS_SAVED_KEY = "unsloth_chat_full_access_saved";
export const FULL_ACCESS_BANNER_HIDDEN_KEY = "unsloth_full_access_banner_hidden";
export const CHAT_SANDBOX_LEVEL_KEY = "unsloth_chat_sandbox_level";

export type PermissionMode = "ask" | "auto" | "off" | "full";
export type SandboxLevel = "high" | "low";
export const CHAT_WEB_FETCH_TOOLS_ENABLED_KEY =
  "unsloth_chat_web_fetch_tools_enabled";
const CHAT_VOICE_MODEL_ID_KEY = "unsloth_chat_voice_model_id";
const CHAT_VOICE_VARIANT_KEY = "unsloth_chat_voice_variant";
const CHAT_STT_VARIANT_KEY = "unsloth_chat_stt_variant";
const CHAT_VOICE_SAVED_ID_KEY = "unsloth_chat_voice_saved_id";
const CHAT_STT_MODEL_ID_KEY = "unsloth_chat_stt_model_id";
const CHAT_VAD_MODEL_ID_KEY = "unsloth_chat_vad_model_id";
export const CHAT_RAG_SOURCE_KEY = "unsloth_chat_rag_source";
export const CHAT_RAG_MODE_KEY = "unsloth_chat_rag_mode";
export const CHAT_RAG_TOP_K_KEY = "unsloth_chat_rag_top_k";
export const CHAT_RAG_AUTOINJECT_KEY = "unsloth_chat_rag_autoinject";
export const CHAT_RAG_AUTOINJECT_MIN_SCORE_KEY =
  "unsloth_chat_rag_autoinject_min_score";
export const CHAT_RAG_OCR_KEY = "unsloth_chat_rag_ocr_scanned";
export const CHAT_RAG_CAPTION_KEY = "unsloth_chat_rag_caption_figures";
// Only model-agnostic modes persist: saved drafter modes no-op without a drafter.
const PERSISTED_SPEC_MODES = new Set(["auto", "ngram", "off"]);

export type { RagSource } from "../utils/rag-source";

export const PENDING_CHAT_ATTACHMENT_KEY = "__pending__";

let pendingAttachmentTargetClaim = 0;

export function readPendingAttachmentTargetClaim(): number {
  return pendingAttachmentTargetClaim;
}

export type RagMode = "hybrid" | "lexical" | "dense";

export const DEFAULT_RAG_SOURCE: RagSource = { type: "thread" };
export const DEFAULT_RAG_MODE: RagMode = "hybrid";
export const DEFAULT_RAG_TOP_K = 5;
export type RagAutoInject = "auto" | "on" | "off";
export const DEFAULT_RAG_AUTOINJECT: RagAutoInject = "auto";
export const DEFAULT_RAG_AUTOINJECT_MIN_SCORE = 0.7;
export const DEFAULT_RAG_OCR = true;
export const DEFAULT_RAG_CAPTION = false;
export const DEFAULT_RESEARCH_WEBSITE_POLICY: ResearchWebsitePolicy = {
  allowedDomains: [],
  blockedDomains: [],
};
export const DEFAULT_RESEARCH_MODEL_TIMEOUT_SECONDS = 0;

function isSupportedResearchModelTimeout(value: number): boolean {
  if (!Number.isSafeInteger(value) || value < 0) return false;
  if (value > MAX_RESEARCH_MODEL_TIMEOUT_SECONDS) return false;
  return value === 0 || value >= MIN_FINITE_RESEARCH_MODEL_TIMEOUT_SECONDS;
}

function loadResearchModelTimeoutSeconds(): number {
  if (typeof window === "undefined") return DEFAULT_RESEARCH_MODEL_TIMEOUT_SECONDS;
  try {
    const raw = window.localStorage.getItem(CHAT_DEEP_RESEARCH_MODEL_TIMEOUT_KEY);
    if (raw === null) return DEFAULT_RESEARCH_MODEL_TIMEOUT_SECONDS;
    const value = Number(raw);
    return isSupportedResearchModelTimeout(value)
      ? value
      : DEFAULT_RESEARCH_MODEL_TIMEOUT_SECONDS;
  } catch {
    return DEFAULT_RESEARCH_MODEL_TIMEOUT_SECONDS;
  }
}

function loadResearchWebsitePolicy(
  stored = readStorageValue(CHAT_DEEP_RESEARCH_WEBSITE_POLICY_KEY),
): ResearchWebsitePolicy {
  if (typeof window === "undefined") return DEFAULT_RESEARCH_WEBSITE_POLICY;
  try {
    const parsed = JSON.parse(
      stored || "{}",
    ) as Partial<ResearchWebsitePolicy>;
    return {
      allowedDomains: Array.isArray(parsed.allowedDomains)
        ? parsed.allowedDomains.filter(
            (value): value is string => typeof value === "string",
          )
        : [],
      blockedDomains: Array.isArray(parsed.blockedDomains)
        ? parsed.blockedDomains.filter(
            (value): value is string => typeof value === "string",
          )
        : [],
    };
  } catch {
    return DEFAULT_RESEARCH_WEBSITE_POLICY;
  }
}

function loadResearchMcpSources(
  stored = readStorageValue(CHAT_DEEP_RESEARCH_MCP_SOURCES_KEY),
): ResearchMcpSource[] {
  if (typeof window === "undefined") return [];
  try {
    return normalizeResearchMcpSources(
      JSON.parse(
        stored || "[]",
      ),
    );
  } catch {
    return [];
  }
}

function saveResearchWebsitePolicy(policy: ResearchWebsitePolicy): void {
  persistSetting(CHAT_DEEP_RESEARCH_WEBSITE_POLICY_KEY, JSON.stringify(policy));
}

function loadRagSource(): RagSource {
  if (typeof window === "undefined") return DEFAULT_RAG_SOURCE;
  try {
    const raw = window.localStorage.getItem(CHAT_RAG_SOURCE_KEY);
    if (!raw) return DEFAULT_RAG_SOURCE;
    return parseRagSource(JSON.parse(raw)) ?? DEFAULT_RAG_SOURCE;
  } catch {
    return DEFAULT_RAG_SOURCE;
  }
}

function saveRagSource(value: RagSource): void {
  persistSetting(CHAT_RAG_SOURCE_KEY, JSON.stringify(value));
}

function loadProjectAttachmentTarget(): ProjectAttachmentTarget {
  return normalizeProjectAttachmentTarget(
    loadString(CHAT_PROJECT_ATTACHMENT_TARGET_KEY, DEFAULT_PROJECT_ATTACHMENT_TARGET),
  );
}

function loadRagMode(): RagMode {
  const raw = loadString(CHAT_RAG_MODE_KEY, DEFAULT_RAG_MODE);
  return raw === "lexical" || raw === "dense" ? raw : "hybrid";
}

function loadRagAutoInject(): RagAutoInject {
  return normalizeStoredRagAutoInject(
    loadString(CHAT_RAG_AUTOINJECT_KEY, DEFAULT_RAG_AUTOINJECT),
  );
}

function loadRagTopK(): number {
  if (typeof window === "undefined") return DEFAULT_RAG_TOP_K;
  try {
    const raw = window.localStorage.getItem(CHAT_RAG_TOP_K_KEY);
    if (raw === null) return DEFAULT_RAG_TOP_K;
    const parsed = Number.parseInt(raw, 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_RAG_TOP_K;
  } catch {
    return DEFAULT_RAG_TOP_K;
  }
}

// Preserves a stored 0: score floors can be 0.
function loadRagNumber(
  key: string,
  fallback: number,
  {
    min,
    max,
    integer = false,
  }: { min: number; max: number; integer?: boolean },
): number {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === null) return fallback;
    const parsed = integer ? Number.parseInt(raw, 10) : Number.parseFloat(raw);
    if (!Number.isFinite(parsed)) return fallback;
    return Math.min(max, Math.max(min, parsed));
  } catch {
    return fallback;
  }
}

const LAST_EXTERNAL_CHECKPOINT_KEY = "unsloth_chat_last_external_checkpoint";

function loadLastExternalCheckpoint(): string | null {
  if (typeof window === "undefined") return null;
  try {
    const value = window.localStorage.getItem(LAST_EXTERNAL_CHECKPOINT_KEY);
    return isExternalModelId(value) ? value : null;
  } catch {
    return null;
  }
}

function isOpaqueModelRef(modelId: string): boolean {
  return isExternalModelId(modelId) || isOllamaManifestRef(modelId);
}

function sameCheckpointIdentity(
  left: string | null | undefined,
  right: string | null | undefined,
): boolean {
  if (!(left && right)) {
    return false;
  }
  // Opaque ids compare exactly; normalizeModelIdentity would fold them.
  if (isOpaqueModelRef(left) || isOpaqueModelRef(right)) {
    return left === right;
  }
  return normalizeModelIdentity(left) === normalizeModelIdentity(right);
}

// Settings are installation-wide: an unowned checkpoint may not claim a global snapshot.
let unownedCheckpointBeforeHydration: string | null = null;

function saveLastExternalCheckpoint(value: string | null): void {
  if (typeof window === "undefined") return;
  try {
    if (value && isExternalModelId(value)) {
      window.localStorage.setItem(LAST_EXTERNAL_CHECKPOINT_KEY, value);
    } else {
      window.localStorage.removeItem(LAST_EXTERNAL_CHECKPOINT_KEY);
    }
  } catch {
    // Non-fatal: selection won't survive a refresh.
  }
}

export type ReasoningStyle =
  | "enable_thinking"
  | "reasoning_effort"
  | "enable_thinking_effort";
export type DiffusionCanvasFrame = {
  block: number;
  step: number;
  total: number;
  text: string;
};
export type LoadedPlacement = {
  offloaded: number | null;
  total: number | null;
  overflowLayers: number | null;
  gpuWeightsMib: number | null;
  hostWeightsMib: number | null;
  diskTableMib?: number | null;
  expertCacheMib: number | null;
};
// x = uncached kilotokens, y = server seconds; sums: n, x, x², x³, x⁴, y, xy, x²y.
export type LivePrefillFit = { first: number; done: number; sums: readonly number[] };
export type LivePrefillProgress = {
  processed: number;
  total: number | null;
  cached: number | null;
  tokPerS: number | null;
  elapsedMs: number | null;
  fit: LivePrefillFit | null;
};
export type LiveDecodeProgress = {
  tokens: number;
  tokPerS: number | null;
  draftN: number | null;
  draftAccepted: number | null;
};
export type LiveGenerationProgress = {
  prefill: LivePrefillProgress | null;
  /** Whether "Processing prompt" is up for this pass; see prefillLabelShown. */
  prefillShown: boolean;
  decode: LiveDecodeProgress | null;
  compacting?: boolean;
  starting?: boolean;
  settled?: boolean;
};
export type PendingImageEditReference = {
  threadId: string | null;
  openaiImageGenerationCallId: string;
  openaiResponseId?: string;
  openaiReasoningItem?: unknown;
};
export type LoadingModelPick = {
  id: string;
  ggufVariant: string | null;
  nativePathToken: string | null;
};
export type ReasoningEffort =
  | "none"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "max"
  | "xhigh";

let hasShownSettingsPersistenceWarning = false;
let customPresetsMutationVersion = 0;
let activePresetMutationVersion = 0;
let activePresetSourceMutationVersion = 0;
let settingsHydrationPromise: Promise<void> | null = null;

function warnSettingsPersistenceFailure(): void {
  if (hasShownSettingsPersistenceWarning) {
    return;
  }
  hasShownSettingsPersistenceWarning = true;
  toast.warning("Chat settings could not be persisted", {
    description: "Your changes apply now, but may reset after refresh.",
  });
}

type SettingsPatch = Parameters<typeof savePersistedChatSettingsPatch>[0];

const SETTINGS_DEBOUNCE_MS = 400;
let pendingPatch: SettingsPatch = {};
let pendingTimer: ReturnType<typeof setTimeout> | null = null;
let inflightFlush: Promise<void> = Promise.resolve();
// Flushes are serial, so newer edits also prune the pending request's retry.
let retryCandidate: SettingsPatch | null = null;

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

// Replaced whole: the backend forbids a merged kbId on the thread variant.
const ATOMIC_SETTING_KEYS = new Set<string>(["ragSource"]);

// Merged one level deeper so one debounce keeps edits to different fields.
const NESTED_MAP_SETTING_KEYS = new Set<string>(["inferenceParamsByModel"]);

const automaticMcpCaps = new WeakSet<SettingsPatch>();

function mergePatch(into: SettingsPatch, more: SettingsPatch): void {
  if (more.maxToolCallsPerMessage !== undefined) {
    if (automaticMcpCaps.has(more)) automaticMcpCaps.add(into);
    else automaticMcpCaps.delete(into);
  }
  // Server forgets before merging: drop older queued edits to forgotten keys.
  const forget = more.forgetInferenceParamsByModel;
  if (forget) {
    const byModel = into.inferenceParamsByModel;
    const merged = { ...into.forgetInferenceParamsByModel };
    for (const [id, keys] of Object.entries(forget)) {
      merged[id] = [...new Set([...(merged[id] ?? []), ...keys])];
      const queued = byModel?.[id];
      if (byModel && queued) {
        byModel[id] = Object.fromEntries(
          Object.entries(queued).filter(([key]) => !keys.includes(key)),
        );
      }
    }
    into.forgetInferenceParamsByModel = merged;
  }
  for (const [key, value] of Object.entries(more)) {
    if (key === "forgetInferenceParamsByModel") {
      continue;
    }
    const intoAny = into as Record<string, unknown>;
    const prev = intoAny[key];
    if (ATOMIC_SETTING_KEYS.has(key)) {
      intoAny[key] = value;
      continue;
    }
    if (!isPlainObject(prev) || !isPlainObject(value)) {
      intoAny[key] = value;
      continue;
    }
    if (!NESTED_MAP_SETTING_KEYS.has(key)) {
      intoAny[key] = { ...prev, ...value };
      continue;
    }
    const merged: Record<string, unknown> = { ...prev };
    for (const [id, entry] of Object.entries(value)) {
      const existing = merged[id];
      merged[id] =
        isPlainObject(existing) && isPlainObject(entry)
          ? { ...existing, ...entry }
          : entry;
    }
    intoAny[key] = merged;
  }
}

const CROSS_WINDOW_SETTINGS = [
  [CHAT_DEEP_RESEARCH_WEBSITE_POLICY_KEY, "researchWebsitePolicy", loadResearchWebsitePolicy],
  [CHAT_DEEP_RESEARCH_MCP_SOURCES_KEY, "researchMcpSources", loadResearchMcpSources],
  [
    CHAT_DEEP_RESEARCH_MODEL_TIMEOUT_KEY,
    "researchModelTimeoutSeconds",
    (raw: string) => (isSupportedResearchModelTimeout(Number(raw)) ? Number(raw) : DEFAULT_RESEARCH_MODEL_TIMEOUT_SECONDS),
  ],
  [CHAT_TOOLS_ENABLED_KEY, "toolsEnabled", (raw: string) => raw === "true"],
  [CHAT_CODE_TOOLS_ENABLED_KEY, "codeToolsEnabled", (raw: string) => raw === "true"],
  [CHAT_WEB_FETCH_TOOLS_ENABLED_KEY, "webFetchToolsEnabled", (raw: string) => raw === "true"],
  [CHAT_DEEP_RESEARCH_ENABLED_KEY, "deepResearchEnabled", (raw: string) => raw === "true"],
  [CHAT_MCP_ENABLED_KEY, "mcpEnabledForChat", (raw: string) => raw === "true"],
] as const;

const CROSS_WINDOW_PARAMS_EDIT = "inferenceParams";

// Edits only: a settings load also rewrites the value keys.
export const CROSS_WINDOW_EDIT_KEY = "unsloth_chat_cross_window_setting_edit";

// Storage events can arrive late; compare revisions, with the nonce breaking ties.
type EditOrder = { revision: number; nonce: number };
const lastEditByKey = new Map<string, EditOrder>();
let editClock = 0;

function acceptEdit(key: string, order: EditOrder | undefined): boolean {
  if (!order) return true; // Older Studio tabs sent only a nonce.
  editClock = Math.max(editClock, order.revision);
  const last = lastEditByKey.get(key);
  if (last && (last.revision > order.revision ||
      (last.revision === order.revision && last.nonce >= order.nonce))) return false;
  lastEditByKey.set(key, order);
  return true;
}

type ModelPick = EditOrder & { serial: number; id: string };
const pickedModelKeys = new Map<string, ModelPick>();
let picks = 0;

function notePickedForModel(id: string | undefined, picked: PersistedInferenceParams, order?: EditOrder): void {
  if (!id) return;
  const pick = { ...(order ?? { revision: editClock, nonce: 1 }), id, serial: ++picks };
  for (const key of Object.keys(picked)) pickedModelKeys.set(`${id}:${key}`, pick);
}

export function latestModelPick(ids: readonly string[], key: PersistedInferenceParamKey): ModelPick | undefined {
  let latest: ModelPick | undefined;
  for (const id of ids) {
    const pick = pickedModelKeys.get(`${id}:${key}`);
    if (!pick) continue;
    if (!latest || (pick.revision - latest.revision || pick.nonce - latest.nonce ||
        pick.serial - latest.serial) > 0) latest = pick;
  }
  return latest;
}

function observeEditClock(): void {
  try {
    const previous = JSON.parse(readStorageValue(CROSS_WINDOW_EDIT_KEY) ?? "null");
    if (Number.isSafeInteger(previous?.revision)) editClock = Math.max(editClock, previous.revision);
  } catch {
    // A malformed previous edit must not block a new one.
  }
}

function nextEditOrder(keys: string[]): EditOrder {
  observeEditClock();
  const order = { revision: ++editClock, nonce: Math.random() };
  for (const key of keys) acceptEdit(key, order);
  return order;
}

async function flushSettingsPatch(keepalive = false): Promise<void> {
  if (Object.keys(pendingPatch).length === 0) return;
  const patch = pendingPatch;
  pendingPatch = {};
  retryCandidate = { ...patch };
  if (automaticMcpCaps.has(patch)) automaticMcpCaps.add(retryCandidate);
  try {
    await savePersistedChatSettingsPatch(patch, { keepalive });
  } catch (error) {
    // extra="forbid" rejects the body for one bad field; drop server-named fields.
    const { patch: retryable, progressed } = retryablePatchAfterFailure(
      retryCandidate,
      error,
    );
    if (automaticMcpCaps.has(retryCandidate)) automaticMcpCaps.add(retryable);
    const retryPatch: SettingsPatch = {};
    mergePatch(retryPatch, retryable);
    mergePatch(retryPatch, pendingPatch);
    pendingPatch = retryPatch;
    warnSettingsPersistenceFailure();
    if (progressed && !keepalive && Object.keys(pendingPatch).length > 0) {
      scheduleSettingsFlush();
    }
  } finally {
    retryCandidate = null;
  }
}

let unsettledFlushes = 0;

function settingsWritesAreDrained(): boolean {
  return (
    pendingTimer === null &&
    Object.keys(pendingPatch).length === 0 &&
    unsettledFlushes === 0
  );
}

function enqueueSettingsFlush(): Promise<void> {
  unsettledFlushes += 1;
  inflightFlush = inflightFlush
    .catch(() => undefined)
    .then(() => flushSettingsPatch())
    .finally(() => {
      unsettledFlushes -= 1;
    });
  return inflightFlush;
}

function scheduleSettingsFlush(): void {
  if (pendingTimer !== null) clearTimeout(pendingTimer);
  pendingTimer = setTimeout(() => {
    pendingTimer = null;
    void enqueueSettingsFlush();
  }, SETTINGS_DEBOUNCE_MS);
}

function saveSettingsPatch(patch: SettingsPatch): void {
  mergePatch(pendingPatch, patch);
  scheduleSettingsFlush();
}

const SETTINGS_FLUSH_TIMEOUT_MS = 2000;

/** Backend reads some settings from SQLite per call: flush before sending. */
export async function flushPendingChatSettings(): Promise<void> {
  const queued = pendingTimer !== null || Object.keys(pendingPatch).length > 0;
  if (!queued && unsettledFlushes === 0) return;
  if (pendingTimer !== null) {
    clearTimeout(pendingTimer);
    pendingTimer = null;
  }
  if (queued) void enqueueSettingsFlush();
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      inflightFlush.catch(() => undefined),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, SETTINGS_FLUSH_TIMEOUT_MS);
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

function flushSettingsOnPageHidden(terminal: boolean): void {
  if (pendingTimer !== null) clearTimeout(pendingTimer);
  const sentNewest = new Set<string>();
  const flushedThreadId = threadSettingsWriteThreadId;
  flushThreadScopedSettingsWrite(terminal);
  if (terminal && flushedThreadId !== null) sentNewest.add(flushedThreadId);
  // Effect cleanup may not run during unload, so send held edits here.
  if (terminal) {
    const heldThreadId = pendingPairingThreadId;
    void commitHeldThreadScopedEditsToTheirThread(true);
    if (heldThreadId !== null) sentNewest.add(heldThreadId);
    beaconUnsettledThreadSettingsWrites(sentNewest);
  }
  drainPreHydrationPatch();
  if (Object.keys(pendingPatch).length === 0) return;
  // Counted: a keepalive PUT in flight could land after the compare-and-set.
  unsettledFlushes += 1;
  inflightFlush = inflightFlush
    .catch(() => undefined)
    .then(() => flushSettingsPatch(true))
    .finally(() => {
      unsettledFlushes -= 1;
    });
}

if (typeof window !== "undefined") {
  window.addEventListener("beforeunload", () => flushSettingsOnPageHidden(true));
  window.addEventListener("pagehide", () => flushSettingsOnPageHidden(true));
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") flushSettingsOnPageHidden(false);
  });
}

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

function readStorageValue(key: string): string | null {
  if (!canUseStorage()) return null;
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorageValue(key: string, raw: string): void {
  if (!canUseStorage()) return;
  try {
    localStorage.setItem(key, raw);
  } catch {
    // Keep the in-memory setting.
  }
}

type MirroredSettingCodec = {
  encode: (value: unknown) => string;
  decode: (raw: string) => unknown;
  readForBackfill?: () => unknown;
};

const BOOLEAN_SETTING: MirroredSettingCodec = {
  encode: (value) => (value ? "true" : "false"),
  decode: (raw) => (raw === "true" ? true : raw === "false" ? false : undefined),
};

const STRING_SETTING: MirroredSettingCodec = {
  encode: (value) => String(value),
  decode: (raw) => raw,
};

const NUMBER_SETTING: MirroredSettingCodec = {
  encode: (value) => String(value),
  decode: (raw) => {
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? parsed : undefined;
  },
};

const JSON_SETTING: MirroredSettingCodec = {
  encode: (value) => JSON.stringify(value),
  decode: (raw) => {
    try {
      return JSON.parse(raw) as unknown;
    } catch {
      return undefined;
    }
  },
};

const MCP_SERVER_IDS_SETTING: MirroredSettingCodec = {
  encode: JSON_SETTING.encode,
  decode: (raw) => {
    const ids = JSON_SETTING.decode(raw);
    return Array.isArray(ids) ? boundedMcpServerIds(ids) : undefined;
  },
};

const RAG_AUTOINJECT_SETTING: MirroredSettingCodec = {
  encode: STRING_SETTING.encode,
  decode: normalizeStoredRagAutoInject,
};

const MIRRORED_SETTINGS = {
  reasoningEnabled: {
    storageKey: CHAT_REASONING_ENABLED_KEY,
    ...BOOLEAN_SETTING,
  },
  toolsEnabled: { storageKey: CHAT_TOOLS_ENABLED_KEY, ...BOOLEAN_SETTING },
  codeToolsEnabled: {
    storageKey: CHAT_CODE_TOOLS_ENABLED_KEY,
    ...BOOLEAN_SETTING,
  },
  webFetchToolsEnabled: {
    storageKey: CHAT_WEB_FETCH_TOOLS_ENABLED_KEY,
    ...BOOLEAN_SETTING,
  },
  deepResearchEnabled: {
    storageKey: CHAT_DEEP_RESEARCH_ENABLED_KEY,
    ...BOOLEAN_SETTING,
  },
  researchWebsitePolicy: {
    storageKey: CHAT_DEEP_RESEARCH_WEBSITE_POLICY_KEY,
    ...JSON_SETTING,
  },
  researchMcpSources: {
    storageKey: CHAT_DEEP_RESEARCH_MCP_SOURCES_KEY,
    ...JSON_SETTING,
  },
  researchModelTimeoutSeconds: {
    storageKey: CHAT_DEEP_RESEARCH_MODEL_TIMEOUT_KEY,
    ...NUMBER_SETTING,
  },
  collapseHtmlArtifacts: {
    storageKey: CHAT_COLLAPSE_HTML_ARTIFACTS_KEY,
    ...BOOLEAN_SETTING,
  },
  allowArtifactNetworkAccess: {
    storageKey: CHAT_ALLOW_ARTIFACT_NETWORK_ACCESS_KEY,
    ...BOOLEAN_SETTING,
  },
  searchImages: { storageKey: CHAT_SEARCH_IMAGES_KEY, ...BOOLEAN_SETTING },
  mcpEnabledForChat: { storageKey: CHAT_MCP_ENABLED_KEY, ...BOOLEAN_SETTING },
  mcpChatServerIds: { storageKey: CHAT_MCP_SERVER_IDS_KEY, ...MCP_SERVER_IDS_SETTING },
  confirmToolCalls: {
    storageKey: CHAT_CONFIRM_TOOL_CALLS_KEY,
    ...BOOLEAN_SETTING,
  },
  permissionMode: {
    storageKey: CHAT_PERMISSION_MODE_KEY,
    ...STRING_SETTING,
    readForBackfill: () =>
      readStorageValue(CHAT_PERMISSION_MODE_KEY) !== null ||
      loadOptionalBool(CHAT_CONFIRM_TOOL_CALLS_KEY) !== null
        ? loadPermissionMode()
        : undefined,
  },
  sandboxLevel: { storageKey: CHAT_SANDBOX_LEVEL_KEY, ...STRING_SETTING },
  ragSource: { storageKey: CHAT_RAG_SOURCE_KEY, ...JSON_SETTING },
  ragMode: { storageKey: CHAT_RAG_MODE_KEY, ...STRING_SETTING },
  ragTopK: { storageKey: CHAT_RAG_TOP_K_KEY, ...NUMBER_SETTING },
  ragAutoInject: {
    storageKey: CHAT_RAG_AUTOINJECT_KEY,
    ...RAG_AUTOINJECT_SETTING,
  },
  ragAutoInjectMinScore: {
    storageKey: CHAT_RAG_AUTOINJECT_MIN_SCORE_KEY,
    ...NUMBER_SETTING,
  },
  ragOcrScanned: { storageKey: CHAT_RAG_OCR_KEY, ...BOOLEAN_SETTING },
  ragCaptionFigures: { storageKey: CHAT_RAG_CAPTION_KEY, ...BOOLEAN_SETTING },
  speculativeType: { storageKey: CHAT_SPECULATIVE_TYPE_KEY, ...STRING_SETTING },
  gpuMemoryMode: { storageKey: CHAT_GPU_MEMORY_MODE_KEY, ...STRING_SETTING },
  expandQuantizations: {
    storageKey: CHAT_EXPAND_QUANTIZATIONS_KEY,
    ...BOOLEAN_SETTING,
  },
  showAllQuantizations: {
    storageKey: CHAT_SHOW_ALL_QUANTIZATIONS_KEY,
    ...BOOLEAN_SETTING,
  },
  fitOnDeviceOnly: {
    storageKey: MODELS_FIT_ON_DEVICE_ONLY_KEY,
    ...BOOLEAN_SETTING,
  },
} satisfies Partial<
  Record<ScalarSettingKey, { storageKey: string } & MirroredSettingCodec>
>;

type MirroredSettingKey = keyof typeof MIRRORED_SETTINGS;

const MIRRORED_SETTING_BY_STORAGE_KEY: ReadonlyMap<
  string,
  { field: MirroredSettingKey } & MirroredSettingCodec
> = new Map(
  Object.entries(MIRRORED_SETTINGS).map(([field, setting]) => [
    setting.storageKey,
    { field: field as MirroredSettingKey, ...setting },
  ]),
);

let mirroredSettingsHydrated = false;
let preHydrationPatch: SettingsPatch | null = null;

function mirrorSettingToBackend(key: string, raw: string): void {
  const setting = MIRRORED_SETTING_BY_STORAGE_KEY.get(key);
  if (!setting) return;
  const value = setting.decode(raw);
  if (value === undefined) return;
  scalarSettingMutationVersions[setting.field] += 1;
  const patch = { [setting.field]: value } as SettingsPatch;
  if (!mirroredSettingsHydrated) {
    preHydrationPatch ??= {};
    mergePatch(preHydrationPatch, patch);
    return;
  }
  saveSettingsPatch(patch);
}

function drainPreHydrationPatch(): void {
  if (!preHydrationPatch) return;
  if (!useChatRuntimeStore.getState().rememberParamsPerModel) delete preHydrationPatch.inferenceParamsByModel;
  mergePatch(pendingPatch, preHydrationPatch);
  preHydrationPatch = null;
}

function flushPreHydrationSettings(): void {
  if (!preHydrationPatch) return;
  const patch = preHydrationPatch;
  preHydrationPatch = null;
  if (!useChatRuntimeStore.getState().rememberParamsPerModel) delete patch.inferenceParamsByModel;
  saveSettingsPatch(patch);
}

function persistGlobalSetting(
  key: string, raw: string, pillChanged = false, publish = true, checkpoint?: string,
): void {
  const changed = pillChanged || readStorageValue(key) !== raw;
  if (!mirroredSettingsHydrated || changed) {
    mirrorSettingToBackend(key, raw);
  }
  writeStorageValue(key, raw);
  if (publish && changed && CROSS_WINDOW_SETTINGS.some(([crossKey]) => crossKey === key)) {
    const pill = MODEL_PILL_BY_STORAGE_KEY.get(key);
    const affected = pill && changedPills(pill, raw === "true");
    const keys = affected
      ? MODEL_PILL_KEYS.filter((field) => field in affected).map((field) => MIRRORED_SETTINGS[field].storageKey)
      : [key];
    const apps = key === CHAT_MCP_ENABLED_KEY ? readStorageValue(CHAT_MCP_SERVER_IDS_KEY) : undefined;
    writeStorageValue(CROSS_WINDOW_EDIT_KEY, JSON.stringify({ key, raw, checkpoint, apps, ...nextEditOrder(keys) }));
  }
}

function persistSetting(key: string, raw: string): void {
  if (MODEL_PILL_STORAGE_KEYS.has(key) && !savingSideEffect) rememberModelPill(key, raw === "true");
  const mirrored = MIRRORED_SETTING_BY_STORAGE_KEY.get(key);
  const pill = MODEL_PILL_BY_STORAGE_KEY.get(key);
  const pillChanged = pill !== undefined && useChatRuntimeStore.getState()[pill] !== (raw === "true");
  // A held edit can run after savingSideEffect has been reset.
  const publish = !savingSideEffect;
  const checkpoint = pill ? useChatRuntimeStore.getState().params.checkpoint : undefined;
  const writeGlobal = () => persistGlobalSetting(key, raw, pillChanged, publish, checkpoint);
  if (
    mirrored &&
    captureThreadScopedEdit(
      mirrored.field,
      writeGlobal,
      pill !== undefined || mirrored.field === "reasoningEnabled" ? raw === "true" : undefined,
    )
  ) {
    return;
  }
  writeGlobal();
}

const THREAD_SETTINGS_DEBOUNCE_MS = 400;

let threadScopedSettingsThreadId: string | null = null;
/** Stands in for a temporary chat's id until its first message. */
const UNSENT_TEMPORARY_CHAT = "unsent-temporary-chat";
const temporaryChatSettings = new Map<string, ThreadScopedSettings>();
// A later snapshot holds inherited values too, so keep the source seen on entry.
let inheritsSystemPrompt = false;
let inheritsReasoningEffort = false;
let activeThreadScopedSettings: ThreadScopedSettings | null = null;
// Captured on thread entry: edits in an open chat must not move the defaults.
let globalThreadScopedDefaults: ThreadScopedSettings | null = null;
let threadSettingsWriteTimer: ReturnType<typeof setTimeout> | null = null;
let threadSettingsWriteThreadId: string | null = null;
let threadSettingsWriteSnapshot: ThreadScopedSettings | null = null;

function readThreadScopedValue(
  state: ChatRuntimeStore,
  key: ThreadScopedSettingKey,
): unknown {
  if (isClampedPillKey(key)) {
    if (!state.modelLoading && !isPillClampedOff(state, key)) return ownPill(state, key);
    return (
      pillOnRecord(key) ??
      (threadScopedSettingsThreadId === null
        ? loadOptionalBool(MIRRORED_SETTINGS[key].storageKey)
        : undefined) ??
      ownPill(state, key)
    );
  }
  if (key === "mcpEnabledForChat") return ownPill(state, key);
  return isThreadScopedParamKey(key)
    ? state.params[key]
    : (state as Record<string, unknown>)[key];
}

function readThreadScopedSettings(
  state: ChatRuntimeStore,
): ThreadScopedSettings {
  const source: Record<string, unknown> = {};
  for (const key of THREAD_SCOPED_SETTING_KEYS) {
    source[key] = readThreadScopedValue(state, key);
  }
  // Drops "full": a stored bypass would return without the warning dialog.
  return sanitizeThreadScopedSettings(source);
}

/** Lists that came from the new chat default, not from a pick in this chat. */
const defaultAppLists = new WeakSet<string[]>();

/** Undefined means every enabled app. */
function defaultChatApps(
  saved = MCP_SERVER_IDS_SETTING.decode(readStorageValue(CHAT_MCP_SERVER_IDS_KEY) ?? ""),
): string[] | undefined {
  const ids = saved as string[] | undefined;
  if (!ids?.length) return undefined;
  defaultAppLists.add(ids);
  return ids;
}

const projectAppLists = new WeakSet<string[]>();
/** MCP or Research was set by hand in this draft: a late project read must not undo it. */
let draftAppsEdited = false;

function holdsProjectApps(state: ChatRuntimeStore): boolean {
  return state.mcpChatServerIds !== undefined && projectAppLists.has(state.mcpChatServerIds);
}

function projectAppsStart(projectIds: readonly string[]): Partial<ChatRuntimeStore> {
  const ids = boundedMcpServerIds(projectIds);
  projectAppLists.add(ids);
  return { ...changedPills("mcpEnabledForChat", ids.length > 0), mcpChatServerIds: ids };
}

function hasPickedApps(state: ChatRuntimeStore): boolean {
  return state.mcpChatServerIds !== undefined && !defaultAppLists.has(state.mcpChatServerIds);
}

const temporaryPillEdits = new Set<string>();

function temporaryChatHoldsPill(state: ChatRuntimeStore, key: string): boolean {
  return state.incognito && temporaryPillEdits.has(key);
}

/** Waits for the project's app list: with one, the pick stays in its chat. */
let heldAppsDefault: ((researchSetSince: boolean) => void) | null = null;
let researchSetSinceHeld = false;

function saveDefaultChatApps(enabled: boolean, ids?: string[]): void {
  const { incognito, activeProjectId, projectMcpServerIds } = useChatRuntimeStore.getState();
  const defaults = changedPills("mcpEnabledForChat", enabled);
  if (incognito) {
    for (const key of Object.keys(defaults)) temporaryPillEdits.add(key);
    return;
  }
  // New chats here start with the project's apps, so a pick here is not the default elsewhere.
  if (projectMcpServerIds) return;
  const save = appsDefaultSave(enabled, ids, defaults);
  if (activeProjectId && projectMcpServerIds === undefined) {
    heldAppsDefault = save;
    researchSetSinceHeld = false;
  } else save(false);
}

function appsDefaultSave(enabled: boolean, ids: string[] | undefined, defaults: ModelPills): (researchSetSince: boolean) => void {
  const { mcpEnabledForChat, deepResearchEnabled, params } = useChatRuntimeStore.getState();
  return (researchSetSince) => {
    const raw = ids && MCP_SERVER_IDS_SETTING.encode(ids);
    const idsChanged = raw !== undefined && raw !== readStorageValue(CHAT_MCP_SERVER_IDS_KEY);
    // First: other windows read the list when the switch below publishes.
    if (raw !== undefined) persistGlobalSetting(CHAT_MCP_SERVER_IDS_KEY, raw);
    rememberModelPill(CHAT_MCP_ENABLED_KEY, enabled, params.checkpoint);
    const changed = idsChanged || mcpEnabledForChat !== enabled;
    persistGlobalSetting(CHAT_MCP_ENABLED_KEY, String(enabled), changed, true, params.checkpoint);
    // Research left on as the default would pause MCP in the next new chat.
    if (researchSetSince) defaults = { mcpEnabledForChat: enabled };
    else if (enabled) {
      rememberModelPill(CHAT_DEEP_RESEARCH_ENABLED_KEY, false, params.checkpoint);
      persistGlobalSetting(CHAT_DEEP_RESEARCH_ENABLED_KEY, "false", deepResearchEnabled, false);
    }
    if (globalThreadScopedDefaults) globalThreadScopedDefaults = { ...globalThreadScopedDefaults, ...defaults };
    if (pairingWindowDefaults) pairingWindowDefaults = { ...pairingWindowDefaults, ...defaults };
    for (const [key, value] of Object.entries(defaults)) {
      if (isHeldThreadScopedField(key)) hydratedDefaultsByHeldField.set(key, value);
    }
  };
}

function appSelectionOwnsPill(state: ChatRuntimeStore, key: string): boolean {
  return hasPickedApps(state) &&
    (key === "mcpEnabledForChat" || (key === "deepResearchEnabled" && state.mcpEnabledForChat));
}

function clearDraftChatSettings(state: ChatRuntimeStore, toDraft: boolean): Partial<ChatRuntimeStore> {
  draftAppsEdited = false;
  const cleared: Partial<ChatRuntimeStore> = {
    codexFastMode: false,
    mcpChatServerIds: defaultChatApps(),
    mcpChatEpoch: state.mcpChatEpoch + 1,
  };
  if (threadScopedSettingsThreadId === null && hasPickedApps(state)) {
    const checkpoint = state.params.checkpoint;
    const remembered = loadModelPills()[checkpoint];
    cleared.mcpEnabledForChat = remembered?.mcpEnabledForChat ?? installationPill(checkpoint, "mcpEnabledForChat");
    cleared.deepResearchEnabled = state.permissionMode !== "full" &&
      !isPillClampedOff(state, "deepResearchEnabled") &&
      !createImageHoldsResearch() &&
      (remembered?.deepResearchEnabled ?? installationPill(checkpoint, "deepResearchEnabled"));
  }
  if (toDraft && threadScopedSettingsThreadId === null && state.projectMcpServerIds) {
    Object.assign(cleared, projectAppsStart(state.projectMcpServerIds));
  }
  return cleared;
}

function readInstallationDefaults(state: ChatRuntimeStore): ThreadScopedSettings {
  const settings = readThreadScopedSettings(state);
  settings.codexFastMode = false;
  delete settings.mcpChatServerIds;
  if (hasPickedApps(state)) {
    settings.mcpEnabledForChat = loadOptionalBool(CHAT_MCP_ENABLED_KEY) ?? false;
    settings.deepResearchEnabled = loadBool(CHAT_DEEP_RESEARCH_ENABLED_KEY, false);
  }
  if (npuPillDefault(state.params.checkpoint, "toolsEnabled") === undefined) return settings;
  const out: Record<string, unknown> = { ...settings };
  for (const key of ["toolsEnabled", "codeToolsEnabled"] as const) {
    out[key] = loadOptionalBool(MIRRORED_SETTINGS[key].storageKey) ?? pillDefault(key);
  }
  return out as ThreadScopedSettings;
}

export function threadScopedDefault<K extends ThreadScopedSettingKey>(
  key: K,
): ThreadScopedSettings[K] | undefined {
  if (threadScopedSettingsThreadId === null) {
    if (!isHeldThreadScopedField(key)) {
      return readThreadScopedSettings(useChatRuntimeStore.getState())[key];
    }
    if (hydratedDefaultsByHeldField.has(key)) {
      return hydratedDefaultsByHeldField.get(key) as ThreadScopedSettings[K];
    }
    return (pairingWindowDefaults ?? globalThreadScopedDefaults)?.[key];
  }
  return defaultsUnderOpenChat(useChatRuntimeStore.getState())?.[key];
}

export function inheritedSystemPrompt(): string | undefined {
  const state = useChatRuntimeStore.getState();
  const prompt = state.params.systemPrompt;
  if (state.settingsHydrated && state.activeThreadId === threadScopedSettingsThreadId &&
      inheritsSystemPrompt && prompt && prompt === threadScopedDefault("systemPrompt")) {
    return prompt;
  }
}

export async function clearInheritedSystemPrompt(prompt: string): Promise<void> {
  const { activeThreadEpoch, params, rememberParamsPerModel } = useChatRuntimeStore.getState();
  const stale = "The prompt or chat changed. Reload to see the current default before clearing it.";
  function checkEditor() {
    const state = useChatRuntimeStore.getState();
    if (state.activeThreadEpoch !== activeThreadEpoch || state.params.checkpoint !== params.checkpoint ||
        state.rememberParamsPerModel !== rememberParamsPerModel || inheritedSystemPrompt() !== prompt) {
      throw new Error(stale);
    }
  }
  checkEditor();
  await flushPendingChatSettings();
  if (!settingsWritesAreDrained()) throw new Error("Chat settings are still saving. Try again.");
  const saved = await getChatSettings();
  checkEditor();
  const savedPerModel = typeof saved.rememberParamsPerModel === "boolean"
    ? saved.rememberParamsPerModel
    : undefined;
  const model = (savedPerModel ?? rememberParamsPerModel) ? params.checkpoint : "";
  const modelPrompt = model ? saved.inferenceParamsByModel?.[model]?.systemPrompt : undefined;
  const globalPrompt = saved.inferenceParams?.systemPrompt;

  const expected: SettingsPatch = savedPerModel === undefined ? {} : { rememberParamsPerModel: savedPerModel };
  const patch: SettingsPatch = {};
  if (globalPrompt === prompt) {
    expected.inferenceParams = { systemPrompt: prompt };
    patch.inferenceParams = { systemPrompt: "" };
  }
  const expectedByModel: Record<string, PersistedInferenceParams> = {};
  const patchByModel: Record<string, PersistedInferenceParams> = {};
  for (const [id, entry] of Object.entries(saved.inferenceParamsByModel ?? {})) {
    if (id && entry?.systemPrompt === prompt) {
      expectedByModel[id] = { systemPrompt: prompt };
      patchByModel[id] = { systemPrompt: "" };
    }
  }
  if (hasKeys(patchByModel)) {
    expected.inferenceParamsByModel = expectedByModel;
    patch.inferenceParamsByModel = patchByModel;
  }
  if (!hasKeys(patch)) throw new Error(stale);
  const result = await savePersistedChatSettingsPatchIfCurrent(
    expected, patch,
    savedPerModel === undefined ? ["rememberParamsPerModel"] : [],
    model && modelPrompt === undefined ? [["inferenceParamsByModel", model, "systemPrompt"]] : [],
  );
  if (!result.applied) throw new Error(stale);

  const state = useChatRuntimeStore.getState();
  const nextByModel = { ...state.paramsByModel };
  observeEditClock();
  let changed = false;
  for (const [id, entry] of Object.entries(nextByModel)) {
    if (entry?.systemPrompt === prompt) {
      nextByModel[id] = { ...entry, systemPrompt: "" };
      notePickedForModel(id, { systemPrompt: "" });
      changed = true;
    }
  }
  if (changed) useChatRuntimeStore.setState({ paramsByModel: nextByModel });
  if (pendingPatch.inferenceParams?.systemPrompt === prompt) {
    pendingPatch.inferenceParams = { ...pendingPatch.inferenceParams, systemPrompt: "" };
  }
  if (pendingPatch.inferenceParamsByModel) {
    for (const [id, entry] of Object.entries(pendingPatch.inferenceParamsByModel)) {
      if (entry?.systemPrompt === prompt) {
        pendingPatch.inferenceParamsByModel = {
          ...pendingPatch.inferenceParamsByModel,
          [id]: { ...entry, systemPrompt: "" },
        };
      }
    }
  }
  if (globalThreadScopedDefaults?.systemPrompt === prompt || threadScopedDefault("systemPrompt") === prompt) {
    noteThreadScopedDefaults({ systemPrompt: "" });
    if (state.activeThreadId === null && state.params.systemPrompt === prompt) {
      useChatRuntimeStore.setState({ params: { ...state.params, systemPrompt: "" } });
    }
  }
}

/** The open chat's saved Thinking choice; unlike the live value it survives clearing the model. */
export function chatSavedThinking(): boolean | undefined {
  return activeThreadScopedSettings?.reasoningEnabled;
}

export function threadScopedOverride<K extends ThreadScopedSettingKey>(
  key: K,
): ThreadScopedSettings[K] | undefined {
  if (isClampedPillKey(key)) {
    return pillOverride(key) as ThreadScopedSettings[K] | undefined;
  }
  // Effort is captured before a model pin can overwrite the live value.
  if (key === "reasoningEffort" && activeThreadScopedSettings?.reasoningEffort !== undefined) {
    return activeThreadScopedSettings.reasoningEffort as ThreadScopedSettings[K];
  }
  if (
    threadSettingsWriteThreadId !== null &&
    threadSettingsWriteThreadId === threadScopedSettingsThreadId
  ) {
    if (threadSettingsWriteSnapshot !== null) {
      if (threadSettingsWriteSnapshot[key] !== undefined) {
        return threadSettingsWriteSnapshot[key];
      }
    } else {
      const live = readThreadScopedSettings(useChatRuntimeStore.getState());
      if (live[key] !== undefined && !isUnownedSampling(key)) return live[key];
    }
  }
  return activeThreadScopedSettings?.[key];
}

/** Values of sliders moved before the first message: also the defaults, but the chat keeps them. */
const draftSamplingEdits = new Map<keyof typeof THREAD_SAMPLING_EDIT_MARKERS, number>();
/** Set when the edited draft had an id (the first one after a launch): reopening it keeps its edits. */
let draftEditsThreadId: string | null = null;
const explicitlyEditedThreadFields = new Set<string>();
type ModelPage = Pick<ChatRuntimeStore, "params" | "paramsByModel" | "rememberParamsPerModel">;
type BegunChat = { state: ModelPage; typed: ThreadScopedSettings; resolved?: ThreadScopedSettings };
const chatsBegunDuringLoad = new Map<string, BegunChat>();
let sentFromDraft: { threadId: string; typed: ThreadScopedSettings } | null = null;

const NEW_CHAT_PARAM_KEYS = ["systemPrompt", "systemVariables", "seed", "repetitionPenalty"] as const;

function typedForNewChat(state: ChatRuntimeStore): ThreadScopedSettings {
  return Object.fromEntries(NEW_CHAT_PARAM_KEYS.filter((key) => loadEdits && key in loadEdits.before).map((key) => [key, state.params[key]]));
}

function newChatParams(page: ModelPage | undefined, checkpoint: string): ThreadScopedSettings {
  if (!page) return {};
  const memory = modelMemory(page, checkpoint);
  return Object.fromEntries(NEW_CHAT_PARAM_KEYS.map((key) => [key, firstSetThreadScopedValue(memory[key], page.params[key])]));
}

function saveChatsLeftDuringLoad(checkpoint: string): void {
  for (const [id, begun] of chatsBegunDuringLoad) {
    // A retry must not pick up the next load or another chat's connected model.
    const model = isExternalModelId(checkpoint) ? begun.state.params.checkpoint : checkpoint;
    const settingsDefaults = begun.resolved ??= sanitizeThreadScopedSettings(newChatParams(begun.state, model));
    if (keepTemporaryChatSettings(id)) {
      temporaryChatSettings.set(id, { ...settingsDefaults, ...temporaryChatSettings.get(id) });
      chatsBegunDuringLoad.delete(id);
      continue;
    }
    void import("../utils/chat-history-storage")
      .then(({ updateStoredChatThread }) => updateStoredChatThread(id, { settingsPatch: {}, settingsDefaults }))
      .then(() => {
        if (chatsBegunDuringLoad.get(id) === begun) chatsBegunDuringLoad.delete(id);
      })
      .catch(() => undefined);
  }
}

/** A new chat stores the installation's level, which is not its own. */
export function chatOwnsReasoningEffort(): boolean {
  return !inheritsReasoningEffort && threadScopedOverride("reasoningEffort") !== undefined;
}

function isFromPreviousModel(key: string): boolean {
  return chatsBegunDuringLoad.has(threadScopedSettingsThreadId ?? "") && isThreadScopedParamKey(key);
}

// A model's recommendation is no edit: storing it pins it over the next model's.
function isUnownedSampling(key: string): boolean {
  return (
    (isRecommendedSamplingKey(key) || isFromPreviousModel(key)) &&
    !explicitlyEditedThreadFields.has(key) &&
    (activeThreadScopedSettings as Record<string, unknown> | null)?.[key] === undefined
  );
}

export function chatOwnedSamplingKeys(): RecommendedSamplingKey[] {
  if (threadScopedSettingsThreadId === null) return [];
  return RECOMMENDED_SAMPLING_KEYS.filter((key) => !isUnownedSampling(key));
}

function withoutUnownedSampling(settings: ThreadScopedSettings): ThreadScopedSettings {
  for (const key of THREAD_SCOPED_PARAM_KEYS) {
    if (isUnownedSampling(key)) delete (settings as Record<string, unknown>)[key];
  }
  return settings;
}

/** Fields a provider constraint moved without persisting; no snapshot may save them. */
const constraintSuppressedThreadFields = new Set<string>();

const CONSTRAINT_SUPPRESSIBLE_KEYS = ["reasoningEnabled", "toolsEnabled"] as const;

function noteConstraintSuppressedThreadField(
  field: (typeof CONSTRAINT_SUPPRESSIBLE_KEYS)[number],
): void {
  if (settingsChatId() === null) return;
  constraintSuppressedThreadFields.add(field);
}

function keepsStoredValueUnderConstraint(
  key: (typeof CONSTRAINT_SUPPRESSIBLE_KEYS)[number],
  threadId: string,
  settings: ThreadScopedSettings,
): boolean {
  return (
    threadId === threadScopedSettingsThreadId &&
    constraintSuppressedThreadFields.has(key) &&
    !explicitlyEditedThreadFields.has(key) &&
    typeof activeThreadScopedSettings?.[key] === "boolean" &&
    settings[key] !== activeThreadScopedSettings[key]
  );
}

function thinkingUnderConstraint(): boolean | undefined {
  if (!constraintSuppressedThreadFields.has("reasoningEnabled") || explicitlyEditedThreadFields.has("reasoningEnabled")) {
    return undefined;
  }
  return activeThreadScopedSettings?.reasoningEnabled ?? globalThreadScopedDefaults?.reasoningEnabled;
}

/** A per-model effort pin shows in the store but belongs to the model, not the chat. */
function pinOwnsLiveReasoningEffort(state: ChatRuntimeStore): boolean {
  return (
    externalReasoningTakesEffort(state) &&
    pinnedReasoningEffort(
      state.params.checkpoint,
      state.reasoningEffortLevels,
    ) !== null
  );
}

let globalReasoningEffortSaved = false;

export function reasoningEffortSaved(): boolean {
  return (
    globalReasoningEffortSaved ||
    activeThreadScopedSettings?.reasoningEffort !== undefined ||
    isHeldThreadScopedField("reasoningEffort")
  );
}

function reasoningEffortOnRecord(): ReasoningEffort | undefined {
  return (
    activeThreadScopedSettings?.reasoningEffort ??
    globalThreadScopedDefaults?.reasoningEffort ??
    effortDisplacedByPin ??
    undefined
  );
}

const CLAMPED_PILL_KEYS = [
  "toolsEnabled",
  "codeToolsEnabled",
  "webFetchToolsEnabled",
  "deepResearchEnabled",
] as const;
type ClampedPillKey = (typeof CLAMPED_PILL_KEYS)[number];

function isClampedPillKey(key: string): key is ClampedPillKey {
  return CLAMPED_PILL_KEYS.some((candidate) => candidate === key);
}

const MODEL_PILL_KEYS = [...CLAMPED_PILL_KEYS, "mcpEnabledForChat"] as const;
type ModelPillKey = (typeof MODEL_PILL_KEYS)[number];
type ModelPills = Partial<Record<ModelPillKey, boolean>>;
const MODEL_PILLS_KEY = "unsloth_chat_pills_by_model";
const MODEL_PILLS_LIMIT = 100;
const MODEL_PILL_BY_STORAGE_KEY: ReadonlyMap<string, ModelPillKey> = new Map(
  MODEL_PILL_KEYS.map((key) => [MIRRORED_SETTINGS[key].storageKey, key]),
);
const MODEL_PILL_STORAGE_KEYS: ReadonlySet<string> = new Set(MODEL_PILL_BY_STORAGE_KEY.keys());

// Fetch's only switch is in Compare, where research never runs, so leave it.
const PILLS_PAUSED_BY_RESEARCH = ["toolsEnabled", "codeToolsEnabled", "mcpEnabledForChat"] as const;

type PillState = Pick<ChatRuntimeStore, ModelPillKey | "pillsUnderResearch" | "reasoningEnabled" | "params">;

function ownPill(state: PillState, key: ModelPillKey): boolean {
  return state.pillsUnderResearch?.[key] ?? state[key];
}

function thinkingExcludesSearch(state: PillState): boolean {
  return state.reasoningEnabled && isKimiCheckpoint(state.params.checkpoint);
}

export function withDeepResearchSpent<T extends PillState>(run: T): T {
  const spent = { ...run, ...run.pillsUnderResearch, deepResearchEnabled: false, pillsUnderResearch: null };
  return run.pillsUnderResearch && thinkingExcludesSearch(run) ? { ...spent, toolsEnabled: false } : spent;
}

function pausePillsForResearch(
  state: ChatRuntimeStore,
  patch: Partial<ChatRuntimeStore>,
): Partial<ChatRuntimeStore> {
  if ("pillsUnderResearch" in patch || !MODEL_PILL_KEYS.some((key) => key in patch)) return patch;
  const next = { ...state, ...patch };
  if (!next.deepResearchEnabled && !state.pillsUnderResearch) return patch;
  const own: ModelPills = {};
  const shown: ModelPills = {};
  // Only a Search given back yields to Thinking; one switched on here turns Thinking off.
  const searchYields = !patch.toolsEnabled && thinkingExcludesSearch(next);
  for (const key of PILLS_PAUSED_BY_RESEARCH) {
    own[key] = patch[key] ?? ownPill(state, key);
    shown[key] =
      !next.deepResearchEnabled &&
      own[key] &&
      !(isClampedPillKey(key) && isPillClampedOff(next, key)) &&
      !(key === "toolsEnabled" && searchYields);
  }
  // Saved once this chat's Research is saved off, or it reopens without Thinking.
  if (!next.deepResearchEnabled && own.toolsEnabled && searchYields && chatEndedResearch()) {
    captureThreadScopedEdit("toolsEnabled", null, false);
  }
  return { ...patch, ...shown, pillsUnderResearch: next.deepResearchEnabled ? own : null };
}

function withPillsPausedForResearch(
  create: StateCreator<ChatRuntimeStore>,
): StateCreator<ChatRuntimeStore> {
  return (_set, get, api) => {
    const write = api.setState;
    api.setState = ((partial: Parameters<typeof write>[0], replace?: false) =>
      write(
        (state) =>
          pausePillsForResearch(state, typeof partial === "function" ? partial(state) : partial),
        replace,
      )) as typeof write;
    const initial = create(api.setState, get, api);
    return { ...initial, ...pausePillsForResearch(initial, { deepResearchEnabled: initial.deepResearchEnabled }) };
  };
}

let modelPillsAppliedFor: string | null = null;
let modelPillsUnderneath: ModelPills = {};
let pillsUnpairedOn: string | null = null;

function rememberModelPill(
  storageKey: string,
  value: boolean,
  checkpoint = useChatRuntimeStore.getState().params.checkpoint,
): void {
  const key = MODEL_PILL_BY_STORAGE_KEY.get(storageKey);
  if (!key || !checkpoint) return;
  saveModelPills(checkpoint, { ...loadModelPills()[checkpoint], [key]: value });
  // On New chat the click also set the installation default.
  if (threadScopedSettingsThreadId === null && pendingPairingThreadId === null) {
    delete modelPillsUnderneath[key];
  }
}

function loadModelPills(): Record<string, ModelPills> {
  try {
    const parsed = JSON.parse(readStorageValue(MODEL_PILLS_KEY) ?? "{}");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function saveModelPills(checkpoint: string, pills: ModelPills): void {
  const all = loadModelPills();
  delete all[checkpoint];
  all[checkpoint] = pills;
  const ids = Object.keys(all);
  for (const id of ids.slice(0, Math.max(0, ids.length - MODEL_PILLS_LIMIT))) delete all[id];
  writeStorageValue(MODEL_PILLS_KEY, JSON.stringify(all));
}

export function rememberedModelPill(
  key: ModelPillKey,
  checkpoint: string | null | undefined,
): boolean | undefined {
  if (!checkpoint || threadScopedSettingsThreadId !== null || pendingPairingThreadId !== null) {
    return undefined;
  }
  return loadModelPills()[checkpoint]?.[key];
}

function installationPill(checkpoint: string, key: ModelPillKey): boolean {
  if (key === "mcpEnabledForChat") return loadOptionalBool(CHAT_MCP_ENABLED_KEY) ?? false;
  return (
    npuPillDefault(checkpoint, key) ??
    loadOptionalBool(MIRRORED_SETTINGS[key].storageKey) ??
    pillDefault(key)
  );
}

function pillOverride(key: ClampedPillKey): boolean | undefined {
  const held = heldThreadScopedParamValue(key);
  if (typeof held === "boolean" || pendingSnapshotReadsLive(key)) {
    const live = useChatRuntimeStore.getState();
    if (!live.modelLoading && !isPillClampedOff(live, key)) return ownPill(live, key);
  }
  if (typeof held === "boolean") return held;
  const stored = activeThreadScopedSettings?.[key];
  return typeof stored === "boolean" ? stored : undefined;
}

function pillOnRecord(key: ClampedPillKey): boolean | undefined {
  return (
    pillOverride(key) ??
    (threadScopedSettingsThreadId !== null
      ? globalThreadScopedDefaults?.[key]
      : undefined)
  );
}

function pendingSnapshotReadsLive(key: ClampedPillKey): boolean {
  return (
    threadSettingsWriteSnapshot === null &&
    threadSettingsWriteThreadId !== null &&
    threadSettingsWriteThreadId === threadScopedSettingsThreadId &&
    (explicitlyEditedThreadFields.has(key) ||
      !constraintSuppressedThreadFields.has(key) ||
      typeof activeThreadScopedSettings?.[key] !== "boolean")
  );
}

// Connections keep their own pill defaults: hosted search and code execution are billed.
function pillDefault(key: ClampedPillKey): boolean {
  return key === "toolsEnabled" || key === "codeToolsEnabled";
}

/** Create image holds the saved Deep Research choice off without changing it. */
function createImageHoldsResearch(): boolean {
  return useCreateImageStore.getState().enabled;
}

function pillPreference(key: ClampedPillKey): boolean {
  return (
    pillOnRecord(key) ??
    (key === "deepResearchEnabled" && createImageHoldsResearch() ? false : undefined) ??
    loadOptionalBool(MIRRORED_SETTINGS[key].storageKey) ??
    pillDefault(key)
  );
}

function isPillClampedOff(
  state: ChatRuntimeStore,
  key: ClampedPillKey,
): boolean {
  if (key === "deepResearchEnabled") {
    return (
      state.incognito ||
      localCheckpointRefusesDeepResearch(state) ||
      externalCheckpointRefusesDeepResearch(state.params.checkpoint)
    );
  }
  if (!state.params.checkpoint || state.modelLoading) return false;
  const capable: Record<
    Exclude<ClampedPillKey, "deepResearchEnabled">,
    boolean
  > = {
    toolsEnabled: state.supportsTools || state.supportsBuiltinWebSearch,
    codeToolsEnabled: state.supportsTools || state.supportsBuiltinCodeExecution,
    webFetchToolsEnabled: state.supportsBuiltinWebFetch,
  };
  return !capable[key];
}

type LocalMediaToolState = Pick<
  ChatRuntimeStore,
  | "supportsTools"
  | "supportsBuiltinImageGeneration"
  | "localImageModelReady"
  | "localVideoModelReady"
>;

/**
 * Create image runs on the image or video model loaded in Unsloth: the chat
 * model calls Unsloth tools and one of them is resident. A hosted image model
 * keeps its own image_generation, so it wins.
 */
export function localImageTool(s: LocalMediaToolState): boolean {
  return (
    !s.supportsBuiltinImageGeneration &&
    s.supportsTools &&
    (s.localImageModelReady || s.localVideoModelReady)
  );
}

/** Local media tools a turn sends in enabled_tools; never the hosted "image_generation". */
export function localMediaToolsForTurn(
  s: LocalMediaToolState & { createImageEnabled: boolean },
): string[] {
  if (!s.createImageEnabled || !localImageTool(s)) return [];
  return [
    ...(s.localImageModelReady ? ["generate_image"] : []),
    ...(s.localVideoModelReady ? ["generate_video"] : []),
  ];
}

type MediaStatusSnapshot = {
  chat_swap_available?: boolean;
  loaded?: boolean;
  yours?: boolean;
  workflows?: string[] | null;
  h3_task?: string | null;
} | null;

export function localMediaReadyFromStatus(
  image: MediaStatusSnapshot,
  video: MediaStatusSnapshot,
): { image: boolean; video: boolean } {
  return {
    image: Boolean(
      image && image.yours !== false && (image.loaded
        ? !image.workflows || image.workflows.includes("txt2img")
        : image.chat_swap_available),
    ),
    // Ref2VA needs reference media the chat tool never sends.
    video: Boolean(
      video?.loaded && video.yours !== false && video.h3_task !== "ref2va",
    ),
  };
}

function heldThreadScopedParamValue(key: string): unknown {
  for (let i = heldThreadScopedEdits.length - 1; i >= 0; i -= 1) {
    if (heldThreadScopedEdits[i].field === key) {
      return heldThreadScopedEdits[i].value;
    }
  }
  return undefined;
}

/** Not `??`: a cleared seed is null, the chat's own choice. */
function firstSetThreadScopedValue(...values: unknown[]): unknown {
  return values.find((value) => value !== undefined);
}

function rowsForQuant(
  state: ChatRuntimeStore,
  rows: Record<string, PersistedInferenceParams>,
  checkpoint: string,
  variant: string | null = state.activeGgufVariant,
): Record<string, PersistedInferenceParams> {
  const row = rows[checkpoint];
  const saved = knownSavedSampling(checkpoint);
  if (saved === undefined) return rows;
  const values = Object.entries((row && otherQuantDefaults(row, checkpoint, variant)) ?? {});
  const moved = recommendedValuesForPick(
    Object.fromEntries(values.filter(([key]) => saved?.[key as keyof SavedSampling] === undefined)),
    state.activePresetSource,
    state.presetEditedKeys,
  );
  return moved ? { ...rows, [checkpoint]: { ...row, ...moved } } : rows;
}

async function readSavedSamplingOfMovableRows(settings: PersistedChatSettings): Promise<void> {
  const movable = Object.entries(settings.inferenceParamsByModel ?? {}).filter(
    ([id, row]) => otherQuantDefaults(row, id, "IQ1_S") ?? otherQuantDefaults(row, id, "Q4_K_M"),
  );
  await Promise.all(
    movable.map(async ([id]) => noteSavedSampling(id, await savedSamplingForMigration(id))),
  );
}

let paramsUnderChatValues: InferenceParams | null = null;

function defaultsUnderOpenChat(state: ChatRuntimeStore): ThreadScopedSettings | null {
  const { checkpoint } = state.params;
  const memory = state.paramsByModel[checkpoint];
  if (!memory || !state.rememberParamsPerModel || paramsUnderChatValues?.checkpoint !== checkpoint) {
    return globalThreadScopedDefaults;
  }
  const own = getReplayedParams(true, rowsForQuant(state, state.paramsByModel, checkpoint), paramsUnderChatValues, checkpoint, true);
  const remembered = THREAD_SCOPED_PARAM_KEYS.filter(
    (key) => memory[key] !== undefined && !(loadEdits && key in loadEdits.before),
  );
  return {
    ...globalThreadScopedDefaults,
    ...Object.fromEntries(remembered.map((key) => [key, own[key]])),
  };
}

function restoreThreadScopedParams(params: InferenceParams): InferenceParams {
  paramsUnderChatValues = params;
  const kept: Record<string, unknown> = {};
  const chat = chatsBegunDuringLoad.get(threadScopedSettingsThreadId ?? "");
  const begun = chat?.resolved ?? newChatParams(chat?.state, params.checkpoint);
  for (const key of THREAD_SCOPED_PARAM_KEYS) {
    const held = firstSetThreadScopedValue(
      heldThreadScopedParamValue(key),
      threadScopedOverride(key),
      begun[key],
    );
    if (held === undefined || isSameThreadScopedValue(held, params[key])) {
      continue;
    }
    kept[key] = held;
  }
  return hasKeys(kept) ? { ...params, ...kept } : params;
}

export function chatSamplingKeys(
  written: Partial<InferenceParams> = {},
): RecommendedSamplingKey[] {
  const threadId = settingsChatId();
  const edited = threadId === null ? undefined : chatEditedSamplingKeys(threadId);
  return RECOMMENDED_SAMPLING_KEYS.filter((key) => {
    if (!isThreadScopedParamKey(key)) return false;
    const marker = THREAD_SAMPLING_EDIT_MARKERS[key];
    const saved =
      threadId === threadScopedSettingsThreadId
        ? activeThreadScopedSettings?.[marker]
        : undefined;
    if (saved !== undefined) return saved;
    if (edited?.has(key)) return true;
    const value = firstSetThreadScopedValue(
      heldThreadScopedParamValue(key),
      threadScopedOverride(key),
    );
    return value !== undefined && !isSameThreadScopedValue(value, written[key]);
  });
}

function withoutActiveThreadParams(
  state: ChatRuntimeStore,
  params: InferenceParams,
): InferenceParams {
  // A served-window clamp is display-only; capture this model with the received limit.
  if (receivedTokenLimit?.checkpoint === params.checkpoint && isExternalModelId(params.checkpoint)) {
    params = { ...params, maxTokens: receivedTokenLimit.value };
  }
  const beforeEdits = params.checkpoint === state.params.checkpoint ? loadEdits?.before : undefined;
  if (threadScopedSettingsThreadId === null && pendingPairingThreadId === null) {
    return { ...params, ...beforeEdits };
  }
  const remembered = params.checkpoint
    ? state.paramsByModel[params.checkpoint]
    : undefined;
  const restored: Record<string, unknown> = {};
  for (const key of THREAD_SCOPED_PARAM_KEYS) {
    const held = heldThreadScopedParamValue(key);
    if (held === undefined && threadScopedOverride(key) === undefined) continue;
    const own = firstSetThreadScopedValue(
      remembered?.[key],
      globalThreadScopedDefaults?.[key],
      held !== undefined ? pairingWindowDefaults?.[key] : undefined,
    );
    if (own === undefined || isSameThreadScopedValue(own, params[key])) {
      continue;
    }
    restored[key] = own;
  }
  return { ...params, ...restored, ...beforeEdits };
}

function withoutCapturedThreadEdits(
  changedParams: PersistedInferenceParams,
  fromModelDefaults: boolean,
): PersistedInferenceParams {
  const shared: PersistedInferenceParams = {};
  for (const [key, value] of Object.entries(changedParams)) {
    if (
      isThreadScopedParamKey(key) &&
      !fromModelDefaults &&
      // By value: a read-back inside the updater finds the pre-edit value.
      captureThreadScopedEdit(key, null, value)
    ) {
      continue;
    }
    (shared as Record<string, unknown>)[key] = value;
  }
  return shared;
}

function noteThreadScopedDefaults(shared: PersistedInferenceParams): void {
  let next: Record<string, unknown> | null = null;
  for (const [key, value] of Object.entries(shared)) {
    if (!isThreadScopedParamKey(key)) continue;
    if (isHeldThreadScopedField(key)) {
      hydratedDefaultsByHeldField.set(key, value);
    }
    if (globalThreadScopedDefaults === null) continue;
    next ??= { ...globalThreadScopedDefaults };
    next[key] = value;
  }
  if (next !== null) globalThreadScopedDefaults = next as ThreadScopedSettings;
}

function isSameThreadScopedValue(next: unknown, current: unknown): boolean {
  if (Object.is(next, current)) return true;
  if (isPlainObject(next) && isPlainObject(current)) {
    const same = (key: string) => String(next[key] ?? "") === String(current[key] ?? "");
    return same("type") && same("kbId") && same("moreKbIds");
  }
  return false;
}

function restoreChatOwnedValues(
  threadId: string,
  settings: ThreadScopedSettings,
): void {
  // Without a model the live value is not the chat's: clearing the model turned it on.
  if (threadId === threadScopedSettingsThreadId && !useChatRuntimeStore.getState().params.checkpoint) {
    settings.reasoningEnabled = activeThreadScopedSettings?.reasoningEnabled;
  }
  // A model forcing thinking on must not overwrite the chat's stored false.
  if (
    threadId === threadScopedSettingsThreadId &&
    !explicitlyEditedThreadFields.has("reasoningEnabled") &&
    activeThreadScopedSettings?.reasoningEnabled === false &&
    settings.reasoningEnabled !== false &&
    useChatRuntimeStore.getState().reasoningAlwaysOn
  ) {
    settings.reasoningEnabled = false;
  }
  if (threadId === threadScopedSettingsThreadId && pinHoldsLiveEffort()) {
    const onRecord = reasoningEffortOnRecord();
    if (onRecord !== undefined) settings.reasoningEffort = onRecord;
  }
  if (keepsStoredValueUnderConstraint("reasoningEnabled", threadId, settings)) {
    settings.reasoningEnabled = activeThreadScopedSettings?.reasoningEnabled;
  } else if (threadId === threadScopedSettingsThreadId) {
    settings.reasoningEnabled = thinkingUnderConstraint() ?? settings.reasoningEnabled;
  }
  if (keepsStoredValueUnderConstraint("toolsEnabled", threadId, settings)) {
    settings.toolsEnabled = activeThreadScopedSettings?.toolsEnabled;
  }
}

/** Full access saved with each chat, as last read from or written to its row. */
const savedChatFullAccess = new Map<string, boolean>();
const SAVED_GRANT_PREFIX = "saved:";
const chatFullAccessDecidedSinceOpen = new Set<string>();

function withSavedChatFullAccess(threadId: string, settings: ThreadScopedSettings): ThreadScopedSettings {
  const fullAccess = savedChatFullAccess.get(threadId);
  return fullAccess === undefined ? settings : { ...settings, fullAccess };
}

function saveChatFullAccess(threadId: string, on: boolean, explicit = false): void {
  if (!explicit && savedChatFullAccess.get(threadId) === on) return;
  chatFullAccessDecidedSinceOpen.add(threadId);
  savedChatFullAccess.set(threadId, on);
  if (threadId === threadScopedSettingsThreadId) {
    explicitlyEditedThreadFields.add("fullAccess");
    scheduleThreadScopedSettingsWrite(threadId);
  } else {
    void mergeThreadScopedSettingsIntoRow(threadId, { fullAccess: on }, false).catch(() => undefined);
  }
}

function saveGrantedChats(grants: ChatFullAccessGrants): void {
  if (!getFullAccessAllowed()) return;
  for (const [runId, grant] of Object.entries(grants)) {
    if (grant.threadId && !runId.startsWith(SAVED_GRANT_PREFIX)) saveChatFullAccess(grant.threadId, true);
  }
}

function revokeChatFullAccessAndForget(state: ChatRuntimeStore): ChatFullAccessGrants {
  if (state.activeThreadId) saveChatFullAccess(state.activeThreadId, false, true);
  return revokeChatFullAccess(state.chatFullAccessGrants, state.activeThreadId, state.chatFullAccessPendingRunId);
}

function revokeFullAccessForPick(state: ChatRuntimeStore): ChatFullAccessGrants {
  let grants = revokeChatFullAccessAndForget(state);
  for (const thread of sideChatThreads) {
    const id = thread();
    if (!id || !hasChatFullAccess(grants, id)) continue;
    saveChatFullAccess(id, false, true);
    grants = revokeChatFullAccess(grants, id);
  }
  return grants;
}

const sideChatThreads = new Set<() => string | undefined>();

export function shareLevelWithSideChat(thread: () => string | undefined): () => void {
  sideChatThreads.add(thread);
  return () => void sideChatThreads.delete(thread);
}

function withoutAlwaysAllowed({ activeThreadId, alwaysAllowToolsBySession }: ChatRuntimeStore) {
  const asking = threadCapturesSampling()
    ? [activeThreadId, ...Array.from(sideChatThreads, (thread) => thread())]
    : undefined;
  return forgetAlwaysAllowed(alwaysAllowToolsBySession, asking);
}

/** For a thread about to hold another conversation; version bump stops late answers recording grants. */
export function forgetChatPermissions(threadId: string): void {
  useChatRuntimeStore.setState((state) => ({
    alwaysAllowToolsBySession: forgetAlwaysAllowed(state.alwaysAllowToolsBySession, [threadId]),
    chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + 1,
  }));
  if (!hasChatFullAccess(useChatRuntimeStore.getState().chatFullAccessGrants, threadId)) return;
  saveChatFullAccess(threadId, false, true);
  dropChatGrants(threadId);
}

function dropChatGrants(threadId: string): void {
  useChatRuntimeStore.setState((state) => {
    if (!hasChatFullAccess(state.chatFullAccessGrants, threadId)) return state;
    const grants = revokeChatFullAccess(state.chatFullAccessGrants, threadId);
    return {
      chatFullAccessGrants: grants,
      ...chatFullAccessPermissionPatch(state, grants, state.activeThreadId),
      queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
    };
  });
}

function restoreSavedChatFullAccess(threadId: string, saved: unknown, fromRemote = false): void {
  if (typeof saved !== "boolean") return;
  if (chatFullAccessDecidedSinceOpen.has(threadId) && !(fromRemote && !saved)) return;
  savedChatFullAccess.set(threadId, saved);
  if (!saved) {
    dropChatGrants(threadId);
    return;
  }
  // Other accounts or a restricted install: Full access is not available, so the saved copy goes.
  if (!getFullAccessAllowed()) {
    saveChatFullAccess(threadId, false);
    return;
  }
  useChatRuntimeStore.getState().grantChatFullAccess({
    runId: `${SAVED_GRANT_PREFIX}${threadId}`,
    threadId,
    sessionId: SAVED_GRANT_PREFIX,
  });
}

function buildThreadScopedSnapshot(threadId: string): ThreadScopedSettings {
  const settings = readThreadScopedSettings(useChatRuntimeStore.getState());
  // Keep the stored level: the sanitizer drops a live "full", erasing it.
  if (
    settings.permissionMode === undefined &&
    threadId === threadScopedSettingsThreadId &&
    activeThreadScopedSettings?.permissionMode !== undefined
  ) {
    settings.permissionMode = activeThreadScopedSettings.permissionMode;
  }
  restoreChatOwnedValues(threadId, settings);
  // Off while the chat was temporary, so saving it must not turn the default on.
  if (temporaryChatSettings.has(threadId)) settings.deepResearchEnabled = false;
  if (threadId === threadScopedSettingsThreadId) withoutUnownedSampling(settings);
  Object.assign(settings, withSavedChatFullAccess(threadId, {}));
  if (threadId === threadScopedSettingsThreadId) {
    for (const marker of Object.values(THREAD_SAMPLING_EDIT_MARKERS)) {
      const value = activeThreadScopedSettings?.[marker];
      if (value !== undefined) settings[marker] = value;
    }
    if (chatPicksResearchOverTools() || useChatRuntimeStore.getState().deepResearchEnabled) {
      settings.researchOverTools = true;
    }
    activeThreadScopedSettings = settings;
  }
  return settings;
}

function keepTemporaryChatSettings(threadId: string): boolean {
  if (threadId !== UNSENT_TEMPORARY_CHAT && !temporaryChatSettings.has(threadId)) return false;
  if (threadId === threadScopedSettingsThreadId) {
    temporaryChatSettings.set(threadId, buildThreadScopedSnapshot(threadId));
    explicitlyEditedThreadFields.clear();
  }
  return true;
}

function settingsChatId(): string | null {
  return threadScopedSettingsThreadId === UNSENT_TEMPORARY_CHAT
    ? UNSENT_TEMPORARY_CHAT
    : useChatRuntimeStore.getState().activeThreadId;
}

function ownUnsentTemporaryChat(): void {
  const { incognito, settingsHydrated, applyThreadScopedSettings } = useChatRuntimeStore.getState();
  if (!incognito || !settingsHydrated) return;
  if (threadScopedSettingsThreadId !== null || pendingPairingThreadId !== null) return;
  applyThreadScopedSettings(UNSENT_TEMPORARY_CHAT, null, { temporary: true });
}

export function ownsUnsentTemporaryChat(): boolean {
  return threadScopedSettingsThreadId === UNSENT_TEMPORARY_CHAT;
}

export function forgetUnsentTemporaryChat(): void {
  if (ownsUnsentTemporaryChat()) flushThreadScopedSettingsWrite();
  temporaryChatSettings.delete(UNSENT_TEMPORARY_CHAT);
  chatsBegunDuringLoad.delete(UNSENT_TEMPORARY_CHAT);
}

export function takeTemporaryChatSettings(
  threadId: string,
  character?: ThreadScopedSettings,
): ThreadScopedSettings | undefined {
  const unsent = temporaryChatSettings.get(UNSENT_TEMPORARY_CHAT);
  const pending = chatsBegunDuringLoad.get(UNSENT_TEMPORARY_CHAT);
  if (pending && !character && !temporaryChatSettings.has(threadId)) {
    chatsBegunDuringLoad.set(threadId, pending);
  }
  chatsBegunDuringLoad.delete(UNSENT_TEMPORARY_CHAT);
  temporaryChatSettings.delete(UNSENT_TEMPORARY_CHAT);
  return temporaryChatSettings.get(threadId) ?? character ?? unsent;
}

export function temporaryChatSettingsForRow(threadId: string): ThreadScopedSettings | undefined {
  if (threadId === threadScopedSettingsThreadId) flushThreadScopedSettingsWrite();
  const percent = unsavedChatAutoCompact.get(threadId);
  const settings = {
    ...temporaryChatSettings.get(threadId),
    ...(percent != null && { autoCompactPercent: percent }),
  };
  return hasKeys(settings) ? settings : undefined;
}

export function saveTemporaryChatSettings(threadId: string): void {
  if (threadId === threadScopedSettingsThreadId) flushThreadScopedSettingsWrite();
  const settings = temporaryChatSettings.get(threadId);
  if (!settings) return;
  temporaryChatSettings.delete(threadId);
  void mergeThreadScopedSettingsIntoRow(threadId, settings).catch(() => undefined);
  const percent = unsavedChatAutoCompact.get(threadId);
  if (percent !== undefined) saveChatAutoCompactPercent(threadId, percent);
}

/** Null when another chat's settings are applied. */
export function threadScopedSettingsSnapshot(threadId: string): ThreadScopedSettings | null {
  return threadId === threadScopedSettingsThreadId ? buildThreadScopedSnapshot(threadId) : null;
}

type PendingThreadField = { value: unknown; status?: "failed" | "settled" };
type PendingThreadFields = Map<string, PendingThreadField>;
const pendingThreadFields = new Map<string, PendingThreadFields>();
export const THREAD_SETTINGS_REVISION_KEY = "unsloth_chat_thread_settings_revision";
let threadSettingsEditVersion = 0;

export function getThreadSettingsEditVersion(): number {
  return threadSettingsEditVersion;
}

function stageThreadFields(threadId: string, changes: ThreadScopedSettings): PendingThreadFields {
  const staged = new Map(pendingThreadFields.get(threadId));
  for (const [key, value] of Object.entries(changes)) {
    if (value !== undefined) staged.set(key, { value });
  }
  if (staged.size > 0) pendingThreadFields.set(threadId, staged);
  return staged;
}

function captureThreadWrite(threadId: string, snapshot: ThreadScopedSettings | null) {
  const settings = buildThreadScopedSnapshot(threadId);
  const patch = Object.fromEntries(
    Object.entries(settings).filter(([key]) => explicitlyEditedThreadFields.has(key)),
  );
  explicitlyEditedThreadFields.clear();
  return {
    fields: stageThreadFields(threadId, patch),
    settingsDefaults: snapshot ?? settings,
  };
}

function threadFieldsPayload(fields: PendingThreadFields): ThreadScopedSettings {
  return Object.fromEntries(Array.from(fields, ([key, entry]) => [key, entry.value]));
}

function unsettledThreadFields(fields: PendingThreadFields): PendingThreadFields {
  return new Map([...fields].filter(([, entry]) => entry.status !== "settled"));
}

function withoutPatchDefaults(
  settingsDefaults: ThreadScopedSettings | undefined,
  fields: PendingThreadFields,
): ThreadScopedSettings | undefined {
  if (!settingsDefaults) return undefined;
  return Object.fromEntries(Object.entries(settingsDefaults).filter(([key]) => !fields.has(key)));
}

function settleThreadFields(threadId: string, settled: PendingThreadFields): void {
  for (const entry of settled.values()) entry.status = "settled";
  const pending = pendingThreadFields.get(threadId);
  if (pending) {
    const remaining = new Map(pending);
    for (const [key, entry] of settled) {
      if (remaining.get(key) === entry) remaining.delete(key);
    }
    if (remaining.size > 0) pendingThreadFields.set(threadId, remaining);
    else pendingThreadFields.delete(threadId);
  }
}

function markThreadFieldsFailed(fields: PendingThreadFields): void {
  for (const entry of fields.values()) {
    if (entry.status !== "settled") entry.status = "failed";
  }
}

function retireFailedThreadFields(threadId: string): void {
  const pending = pendingThreadFields.get(threadId);
  if (!pending) return;
  const failed = new Map([...pending].filter(([, entry]) => entry.status === "failed"));
  if (failed.size) settleThreadFields(threadId, failed);
}

function acknowledgeThreadFields(threadId: string, written: PendingThreadFields): void {
  settleThreadFields(threadId, written);
  if (!canUseStorage()) return;
  try {
    // Not randomUUID: Studio on a LAN address is not a secure context.
    localStorage.setItem(THREAD_SETTINGS_REVISION_KEY, `${Date.now()}-${Math.random()}`);
  } catch {
    // Reopening the thread still reads its persisted settings.
  }
}

const THREAD_SETTINGS_REPLAY_KEY = "unsloth_chat_thread_settings_replay";
const THREAD_SETTINGS_REPLAY_TIMEOUT_MS = 10_000;

function rememberThreadSettingsForReplay(
  threadId: string,
  body: Record<string, unknown>,
): void {
  if (!canUseStorage()) return;
  try {
    const raw = localStorage.getItem(THREAD_SETTINGS_REPLAY_KEY);
    const pending = raw ? (JSON.parse(raw) as Record<string, unknown>) : {};
    pending[threadId] = body;
    localStorage.setItem(THREAD_SETTINGS_REPLAY_KEY, JSON.stringify(pending));
  } catch {
    // A full or unavailable store just means no replay; the beacon may still land.
  }
}

/** Safe to always run: the body has its seq, so a landed write is refused. */
export function replayUnconfirmedThreadSettings(): void {
  // Once per session: resending would race two writes with the same seq.
  if (threadSettingsReplayStarted) return;
  threadSettingsReplayStarted = true;
  if (!canUseStorage()) return;
  let pending: Record<string, unknown> = {};
  try {
    const raw = localStorage.getItem(THREAD_SETTINGS_REPLAY_KEY);
    if (!raw) return;
    pending = JSON.parse(raw) as Record<string, unknown>;
  } catch {
    localStorage.removeItem(THREAD_SETTINGS_REPLAY_KEY);
    return;
  }
  const sent: Promise<unknown>[] = [];
  for (const [threadId, body] of Object.entries(pending)) {
    const timeout = new AbortController();
    const timer = setTimeout(() => timeout.abort(), THREAD_SETTINGS_REPLAY_TIMEOUT_MS);
    const request = authFetch(`/api/chat/threads/${encodeURIComponent(threadId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: timeout.signal,
    })
      .finally(() => {
        clearTimeout(timer);
        forgetThreadReads([threadId]);
      })
      // authFetch also resolves for 404 and 5xx, so only ok means it landed.
      .then((res) => {
        if (res.ok) forgetReplayedThreadSettings(threadId, body);
      })
      .catch(() => undefined);
    sent.push(request);
  }
  // Writes wait on this: a replay has the old writer id and could revert new edits.
  threadSettingsReplaySettled = Promise.all(sent).then(() => undefined);
}

let threadSettingsReplaySettled: Promise<void> = Promise.resolve();
let threadSettingsReplayStarted = false;

function forgetReplayedThreadSettings(
  threadId: string,
  expected?: unknown,
): void {
  if (!canUseStorage()) return;
  try {
    const raw = localStorage.getItem(THREAD_SETTINGS_REPLAY_KEY);
    if (!raw) return;
    const pending = JSON.parse(raw) as Record<string, unknown>;
    if (
      expected !== undefined &&
      JSON.stringify(pending[threadId]) !== JSON.stringify(expected)
    ) {
      return;
    }
    delete pending[threadId];
    if (Object.keys(pending).length === 0) {
      localStorage.removeItem(THREAD_SETTINGS_REPLAY_KEY);
    } else {
      localStorage.setItem(THREAD_SETTINGS_REPLAY_KEY, JSON.stringify(pending));
    }
  } catch {
    // A leftover only costs one more replay next time.
  }
}

const unsavedChatAutoCompact = new Map<string, number | null>();
const chatAutoCompactWrites = new Map<string, Promise<void>>();
// Accepted but not yet read back: a GET sent before the PATCH can still return the older value.
const settledChatAutoCompact = new Set<string>();

function saveChatAutoCompactPercent(threadId: string, percent: number | null): void {
  unsavedChatAutoCompact.set(threadId, percent);
  settledChatAutoCompact.delete(threadId);
  if (temporaryChatSettings.has(threadId)) return;
  threadSettingsEditVersion += 1;
  const next = (chatAutoCompactWrites.get(threadId) ?? Promise.resolve()).then(async () => {
    if (!unsavedChatAutoCompact.has(threadId)) return;
    const latest = unsavedChatAutoCompact.get(threadId) ?? null;
    try {
      const response = await authFetch(`/api/chat/threads/${encodeURIComponent(threadId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ settingsPatch: { autoCompactPercent: latest } }),
      });
      if (response.ok && unsavedChatAutoCompact.get(threadId) === latest) {
        settledChatAutoCompact.add(threadId);
      }
      if (response.ok && canUseStorage()) {
        localStorage.setItem(THREAD_SETTINGS_REVISION_KEY, `${Date.now()}-${Math.random()}`);
      }
    } catch {
      // Kept as unsaved; the next pick or pairing sends it again.
    }
  });
  chatAutoCompactWrites.set(threadId, next);
  void next.finally(() => {
    if (chatAutoCompactWrites.get(threadId) === next) chatAutoCompactWrites.delete(threadId);
  });
}

export function sendThreadScopedSettingsBeacon(
  threadId: string,
  snapshot: ThreadScopedSettings | null,
  merge = false,
): Promise<boolean> {
  if (keepTemporaryChatSettings(threadId)) return Promise.resolve(true);
  const { fields, settingsDefaults } = merge
    ? { fields: stageThreadFields(threadId, snapshot ?? {}), settingsDefaults: undefined }
    : captureThreadWrite(threadId, snapshot);
  if (!fields.size && !settingsDefaults) return Promise.resolve(true);
  const body = {
    settingsPatch: threadFieldsPayload(fields),
    settingsDefaults: withoutPatchDefaults(settingsDefaults, fields),
    settingsSeq: nextThreadSettingsSeq(),
    settingsWriter: threadSettingsWriter,
  };
  // Stop queued and in-flight writes so no older one lands after the beacon.
  takeThreadSettingsWriteTicket(threadId);
  threadSettingsWriteAborts.get(threadId)?.abort();
  rememberThreadSettingsForReplay(threadId, body);
  return authFetch(`/api/chat/threads/${encodeURIComponent(threadId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    keepalive: true,
  })
    .then((response) => {
      if (response.ok) acknowledgeThreadFields(threadId, fields);
      return response.ok;
    })
    .finally(() => forgetThreadReads([threadId]))
    .catch(() => false);
}

const threadSettingsWriteChains = new Map<string, Promise<unknown>>();
const threadSettingsWriteTickets = new Map<string, number>();

const threadSettingsWriteAborts = new Map<string, AbortController>();

/** Writer id plus a counter (never a clock) lets the server refuse this tab's older writes. */
const threadSettingsWriter = crypto.randomUUID();
let lastThreadSettingsSeq = 0;

function nextThreadSettingsSeq(): number {
  lastThreadSettingsSeq += 1;
  return lastThreadSettingsSeq;
}

function takeThreadSettingsWriteTicket(threadId: string): number {
  const ticket = (threadSettingsWriteTickets.get(threadId) ?? 0) + 1;
  threadSettingsWriteTickets.set(threadId, ticket);
  return ticket;
}

function writeThreadScopedSettings(
  threadId: string,
  snapshot: ThreadScopedSettings | null,
): Promise<boolean> {
  const { fields, settingsDefaults } = captureThreadWrite(threadId, snapshot);
  // The seq marks when the edit happened, not when the request was sent.
  const settingsSeq = nextThreadSettingsSeq();
  const ticket = takeThreadSettingsWriteTicket(threadId);
  const previous = threadSettingsWriteChains.get(threadId) ?? Promise.resolve();
  const next = previous
    .catch(() => undefined)
    // Previous session's replays go first: their writer id differs, so nothing else orders them.
    .then(() => threadSettingsReplaySettled)
    .catch(() => undefined)
    .then(async () => {
      if ((threadSettingsWriteTickets.get(threadId) ?? ticket) !== ticket) {
        return true;
      }
      const controller = new AbortController();
      threadSettingsWriteAborts.set(threadId, controller);
      const sending = unsettledThreadFields(fields);
      try {
        const { updateStoredChatThread } = await import(
          "../utils/chat-history-storage"
        );
        await updateStoredChatThread(
          threadId,
          {
            settingsPatch: threadFieldsPayload(sending),
            settingsDefaults: withoutPatchDefaults(settingsDefaults, sending),
            settingsSeq,
            settingsWriter: threadSettingsWriter,
          },
          { signal: controller.signal },
        );
        acknowledgeThreadFields(threadId, sending);
        forgetReplayedThreadSettings(threadId);
        return true;
      } catch {
        if (!controller.signal.aborted) {
          markThreadFieldsFailed(sending);
          warnSettingsPersistenceFailure();
        }
        return controller.signal.aborted;
      } finally {
        if (threadSettingsWriteAborts.get(threadId) === controller) {
          threadSettingsWriteAborts.delete(threadId);
        }
      }
    })
    .finally(() => {
      if (threadSettingsWriteChains.get(threadId) === next) {
        threadSettingsWriteChains.delete(threadId);
        threadSettingsWriteTickets.delete(threadId);
      }
    });
  threadSettingsWriteChains.set(threadId, next);
  return next;
}

export async function settleThreadScopedSettingsForCopy(
  threadId: string,
): Promise<void> {
  if (pendingPairingThreadId === threadId) {
    await commitHeldThreadScopedEditsToTheirThread();
  }
  if (!(await awaitThreadScopedSettingsWrite(threadId))) {
    throw new Error("This chat's settings could not be saved before copying it");
  }
}

export async function awaitThreadScopedSettingsWrite(
  threadId: string,
): Promise<boolean> {
  if (threadSettingsWriteThreadId === threadId) {
    flushThreadScopedSettingsWrite();
  }
  await chatAutoCompactWrites.get(threadId);
  const chain = threadSettingsWriteChains.get(threadId);
  if (chain === undefined) return true;
  const landed = await chain.catch(() => false);
  return landed !== false;
}

export async function awaitStartedThreadScopedSettingsWrites(): Promise<void> {
  // A settled chain can leave a newer one; bounded so it cannot hang.
  for (let pass = 0; pass < 20 && threadSettingsWriteChains.size > 0; pass += 1) {
    await Promise.allSettled([...threadSettingsWriteChains.values()]);
  }
}

function flushThreadScopedSettingsWrite(keepalive = false): void {
  if (threadSettingsWriteTimer !== null) {
    clearTimeout(threadSettingsWriteTimer);
    threadSettingsWriteTimer = null;
  }
  const threadId = threadSettingsWriteThreadId;
  const snapshot = threadSettingsWriteSnapshot;
  threadSettingsWriteThreadId = null;
  threadSettingsWriteSnapshot = null;
  if (threadId === null) return;
  if (keepalive) {
    void sendThreadScopedSettingsBeacon(threadId, snapshot);
    return;
  }
  trackUnsettledThreadSettingsWrite(threadId, snapshot);
}

function trackUnsettledThreadSettingsWrite(
  threadId: string,
  snapshot: ThreadScopedSettings | null,
): void {
  if (keepTemporaryChatSettings(threadId)) return;
  // Identity, not value: two edits can both carry a null snapshot.
  const entry: UnsettledThreadSettingsWrite = { snapshot };
  unsettledThreadSettingsWrites.set(threadId, entry);
  void writeThreadScopedSettings(threadId, snapshot).then((landed) => {
    if (landed && unsettledThreadSettingsWrites.get(threadId) === entry) {
      unsettledThreadSettingsWrites.delete(threadId);
    }
  });
}

type UnsettledThreadSettingsWrite = { snapshot: ThreadScopedSettings | null };

const unsettledThreadSettingsWrites = new Map<
  string,
  UnsettledThreadSettingsWrite
>();

function beaconUnsettledThreadSettingsWrites(
  alreadySent: ReadonlySet<string>,
): void {
  const unsettled = [...unsettledThreadSettingsWrites];
  unsettledThreadSettingsWrites.clear();
  for (const [threadId, entry] of unsettled) {
    if (alreadySent.has(threadId)) continue;
    void sendThreadScopedSettingsBeacon(threadId, entry.snapshot);
  }
}

function scheduleThreadScopedSettingsWrite(
  threadId: string,
  snapshot: ThreadScopedSettings | null = null,
): void {
  if (
    threadSettingsWriteThreadId !== null &&
    threadSettingsWriteThreadId !== threadId
  ) {
    flushThreadScopedSettingsWrite();
  }
  threadSettingsEditVersion += 1;
  threadSettingsWriteThreadId = threadId;
  threadSettingsWriteSnapshot = snapshot;
  if (threadSettingsWriteTimer !== null) clearTimeout(threadSettingsWriteTimer);
  threadSettingsWriteTimer = setTimeout(() => {
    threadSettingsWriteTimer = null;
    const pendingThreadId = threadSettingsWriteThreadId;
    const pendingSnapshot = threadSettingsWriteSnapshot;
    threadSettingsWriteThreadId = null;
    threadSettingsWriteSnapshot = null;
    if (pendingThreadId !== null) {
      trackUnsettledThreadSettingsWrite(pendingThreadId, pendingSnapshot);
    }
  }, THREAD_SETTINGS_DEBOUNCE_MS);
}

let pendingPairingThreadId: string | null = null;
let pairingWindowDefaults: ThreadScopedSettings | null = null;
let pairingWindowDefaultsThreadId: string | null = null;
let heldThreadScopedEdits: {
  field: string;
  writeGlobal: (() => void) | null;
  value?: unknown;
}[] = [];

export function beginThreadScopedPairing(threadId: string): void {
  if (pendingPairingThreadId === threadId) return;
  releaseHeldThreadScopedEdits();
  pendingPairingThreadId = threadId;
  // Sample defaults once per chat: on retry the edit is already in the store.
  if (pairingWindowDefaultsThreadId !== threadId) {
    pairingWindowDefaultsThreadId = threadId;
    pairingWindowDefaults =
      threadScopedSettingsThreadId === null
        ? readInstallationDefaults(useChatRuntimeStore.getState())
        : globalThreadScopedDefaults;
  }
  openThreadScopedPairingGate(threadId);
}

function holdDraftSamplingEdits(saved: ThreadScopedSettings | null): void {
  const state = useChatRuntimeStore.getState();
  const modelToCome = state.modelLoading || !state.params.checkpoint;
  const itsOwn = modelToCome ? modelMemory(state, modelOnPage(state)) : {};
  const held: typeof heldThreadScopedEdits = [];
  for (const [key, value] of draftSamplingEdits) {
    const edited = state.presetEditedKeys.includes(key);
    // Replaced since, or about to be by the model to come.
    if (state.params[key] !== value || (itsOwn[key] ?? value) !== value) continue;
    if (saved?.[key] !== undefined || (modelToCome && !edited)) continue;
    held.push(
      { field: THREAD_SAMPLING_EDIT_MARKERS[key], writeGlobal: null, value: edited },
      { field: key, writeGlobal: null, value },
    );
  }
  // First, as edits made since the send are newer.
  heldThreadScopedEdits.unshift(...held);
  draftSamplingEdits.clear();
}

function openThreadScopedPairingGate(threadId: string): void {
  if (!useChatRuntimeStore.getState().threadScopedSettingsPending) {
    useChatRuntimeStore.setState({ threadScopedSettingsPending: true });
  }
  if (!pairingSettledByThreadId.has(threadId)) {
    let resolve!: () => void;
    const promise = new Promise<void>((r) => {
      resolve = r;
    });
    pairingSettledByThreadId.set(threadId, { promise, resolve });
  }
}

function closeThreadScopedPairingGate(threadId: string | null): void {
  if (threadId !== null) {
    pairingSettledByThreadId.get(threadId)?.resolve();
    pairingSettledByThreadId.delete(threadId);
  }
  const stillWaiting =
    pendingPairingThreadId !== null &&
    pairingSettledByThreadId.has(pendingPairingThreadId);
  if (useChatRuntimeStore.getState().threadScopedSettingsPending !== stillWaiting) {
    useChatRuntimeStore.setState({ threadScopedSettingsPending: stillWaiting });
  }
}

const pairingSettledByThreadId = new Map<
  string,
  { promise: Promise<void>; resolve: () => void }
>();

export function deferWhileThreadSettingsLoad(apply: () => void): boolean {
  const { activeThreadId } = useChatRuntimeStore.getState();
  if (activeThreadId === null || activeThreadId !== pendingPairingThreadId) return false;
  const gate = pairingSettledByThreadId.get(activeThreadId);
  if (!gate) return false;
  void gate.promise.then(() => {
    if (
      threadScopedSettingsThreadId === activeThreadId &&
      pendingPairingThreadId !== activeThreadId &&
      useChatRuntimeStore.getState().activeThreadId === activeThreadId
    ) {
      apply();
    }
  });
  return true;
}

/** False: the wait ran out and callers must stop. */
export function awaitThreadScopedPairing(
  threadId: string | null | undefined,
): Promise<boolean> {
  if (!threadId) return Promise.resolve(true);
  const gate = pairingSettledByThreadId.get(threadId);
  if (!gate) return Promise.resolve(true);
  return Promise.race([
    gate.promise.then(() => true),
    new Promise<boolean>((resolve) =>
      setTimeout(() => resolve(false), THREAD_PAIRING_WAIT_MS),
    ),
  ]);
}

// Must exceed the worst-case read with retries.
const THREAD_PAIRING_WAIT_MS = 30_000;

export function releaseHeldThreadScopedEdits(): void {
  const held = heldThreadScopedEdits;
  const threadId = pendingPairingThreadId;
  heldThreadScopedEdits = [];
  pendingPairingThreadId = null;
  pairingWindowDefaultsThreadId = null;
  closeThreadScopedPairingGate(threadId);
  for (const edit of held) {
    hydratedDefaultsByHeldField.delete(edit.field);
    edit.writeGlobal?.();
  }
}

export function commitHeldThreadScopedEditsToTheirThread(
  keepalive = false,
): Promise<void> {
  const threadId = pendingPairingThreadId;
  const held = heldThreadScopedEdits;
  heldThreadScopedEdits = [];
  pendingPairingThreadId = null;
  // pairingWindowDefaultsThreadId stays set: a retry would resample the edit as a default.
  closeThreadScopedPairingGate(null);
  if (threadId === null || held.length === 0) return Promise.resolve();
  const changes = withSavedChatFullAccess(threadId, heldThreadScopedChanges(held));
  restoreDefaultsOverCommittedEdits(threadId, held);
  if (keepalive) {
    void sendThreadScopedSettingsBeacon(threadId, changes, true);
    return Promise.resolve();
  }
  // Returned, not fire-and-forget: forking copies settings_json server side.
  return mergeThreadScopedSettingsIntoRow(threadId, changes);
}

function restoreDefaultsOverCommittedEdits(
  threadId: string,
  held: { field: string }[],
): void {
  if (useChatRuntimeStore.getState().activeThreadId === threadId) return;
  const before = (pairingWindowDefaults ?? globalThreadScopedDefaults) as Record<
    string,
    unknown
  > | null;
  const fields: Record<string, unknown> = {};
  const params: Record<string, unknown> = {};
  for (const edit of held) {
    const value = hydratedDefaultsByHeldField.has(edit.field)
      ? hydratedDefaultsByHeldField.get(edit.field)
      : before?.[edit.field];
    hydratedDefaultsByHeldField.delete(edit.field);
    if (value === undefined) continue;
    if (isThreadScopedParamKey(edit.field)) {
      params[edit.field] = value;
    } else {
      fields[edit.field] = value;
    }
  }
  if (!hasKeys(fields) && !hasKeys(params)) return;
  // setState, not setParams, which would persist these to defaults and model memory.
  useChatRuntimeStore.setState((state) => {
    for (const key of CLAMPED_PILL_KEYS) {
      if (key in fields) {
        fields[key] = fields[key] === true && !isPillClampedOff(state, key);
      }
    }
    return hasKeys(params)
      ? ({ ...fields, params: { ...state.params, ...params } } as Partial<ChatRuntimeStore>)
      : (fields as Partial<ChatRuntimeStore>);
  });
}

function heldThreadScopedChanges(
  held: { field: string; value?: unknown }[],
): ThreadScopedSettings {
  const edited: Record<string, unknown> = {};
  const live = useChatRuntimeStore.getState();
  for (const edit of held) {
    edited[edit.field] =
      edit.value !== undefined &&
      (edit.field === "reasoningEffort" ||
        edit.field === "codexFastMode" ||
        edit.field === "mcpChatServerIds" ||
        edit.field === "mcpEnabledForChat" ||
        edit.field === "deepResearchEnabled" ||
        isThreadEditMarker(edit.field) ||
        (isClampedPillKey(edit.field) &&
          (live.modelLoading || isPillClampedOff(live, edit.field))))
        ? edit.value
        : readThreadScopedValue(
            live,
            edit.field as ThreadScopedSettingKey,
          );
  }
  return sanitizeThreadScopedSettings(edited);
}

export async function mergeThreadScopedSettingsIntoRow(
  threadId: string,
  changes: ThreadScopedSettings,
  supersede = true,
): Promise<void> {
  const fields = stageThreadFields(threadId, changes);
  const settingsSeq = nextThreadSettingsSeq();
  const ticket = supersede ? takeThreadSettingsWriteTicket(threadId) : null;
  const previous = threadSettingsWriteChains.get(threadId) ?? Promise.resolve();
  const next = previous
    .catch(() => undefined)
    .then(() => threadSettingsReplaySettled)
    .catch(() => undefined)
    .then(async () => {
      if (ticket !== null && (threadSettingsWriteTickets.get(threadId) ?? ticket) !== ticket) {
        return;
      }
      const sending = unsettledThreadFields(fields);
      if (!sending.size) return;
      try {
        const { updateStoredChatThread } = await import(
          "../utils/chat-history-storage"
        );
        await updateStoredChatThread(threadId, {
          settingsPatch: threadFieldsPayload(sending),
          settingsSeq,
          settingsWriter: threadSettingsWriter,
        });
        acknowledgeThreadFields(threadId, sending);
        forgetReplayedThreadSettings(threadId);
      } catch (error) {
        markThreadFieldsFailed(sending);
        warnSettingsPersistenceFailure();
        throw error;
      }
    })
    .finally(() => {
      if (threadSettingsWriteChains.get(threadId) === next) {
        threadSettingsWriteChains.delete(threadId);
        threadSettingsWriteTickets.delete(threadId);
      }
    });
  threadSettingsWriteChains.set(threadId, next);
  return next;
}

const hydratedDefaultsByHeldField = new Map<string, unknown>();

function isHeldThreadScopedField(field: string): boolean {
  return heldThreadScopedEdits.some((edit) => edit.field === field);
}

export function threadCapturesSampling(): boolean {
  const threadId = settingsChatId();
  return (
    threadId !== null &&
    (threadId === threadScopedSettingsThreadId || threadId === pendingPairingThreadId)
  );
}

function captureThreadScopedEdit(
  field: string,
  writeGlobal: (() => void) | null = null,
  value?: unknown,
): boolean {
  if (!isThreadOwnedSettingKey(field)) return false;
  ownUnsentTemporaryChat();
  const threadId = settingsChatId();
  if (threadId === null) return false;
  if (threadId === threadScopedSettingsThreadId) {
    if (isThreadEditMarker(field) && typeof value === "boolean") {
      activeThreadScopedSettings = { ...activeThreadScopedSettings, [field]: value };
    }
    if (field === "systemPrompt") inheritsSystemPrompt = false;
    if (field === "reasoningEffort" && value !== undefined) {
      inheritsReasoningEffort = false;
      activeThreadScopedSettings = {
        ...activeThreadScopedSettings,
        reasoningEffort: value as ReasoningEffort,
      };
    }
    if ((isClampedPillKey(field) || field === "reasoningEnabled") && typeof value === "boolean") {
      activeThreadScopedSettings = {
        ...activeThreadScopedSettings,
        [field]: value,
      };
    }
    explicitlyEditedThreadFields.add(field);
    constraintSuppressedThreadFields.delete(field);
    scheduleThreadScopedSettingsWrite(threadId);
    return true;
  }
  if (threadId === pendingPairingThreadId) {
    heldThreadScopedEdits.push({ field, writeGlobal, value });
    return true;
  }
  return false;
}

function persistLoadDerivedSetting(
  key: string,
  raw: string,
  stillCurrent: boolean,
): void {
  if (!mirroredSettingsHydrated) {
    writeStorageValue(key, raw);
    return;
  }
  if (!stillCurrent) return;
  persistSetting(key, raw);
}

function loadBool(key: string, fallback: boolean): boolean {
  const raw = loadOptionalBool(key);
  return raw ?? fallback;
}

export function loadOptionalBool(key: string): boolean | null {
  const raw = readStorageValue(key);
  if (raw === null) return null;
  return raw === "true";
}

// NPU Search/Code default off unless saved: tools stop FastFlowLM speculative decoding (ROCm/FastFlowLM#1016).
function npuPillDefault(
  checkpoint: string | null | undefined,
  key: string,
): boolean | undefined {
  if (!isNpuModelId(checkpoint)) return undefined;
  if (key !== "toolsEnabled" && key !== "codeToolsEnabled") return undefined;
  return loadOptionalBool(MIRRORED_SETTINGS[key].storageKey) ?? false;
}

export function resolveToolsEnabledOnLoad(
  supportsTools: boolean,
  checkpoint?: string | null,
): {
  toolsEnabled: boolean;
  codeToolsEnabled: boolean;
  deepResearchEnabled: boolean;
} {
  if (!supportsTools) {
    return {
      toolsEnabled: false,
      codeToolsEnabled: false,
      deepResearchEnabled: false,
    };
  }
  const live = useChatRuntimeStore.getState();
  const model = checkpoint ?? live.params.checkpoint;
  const remembered =
    threadScopedSettingsThreadId === null && pendingPairingThreadId === null && model
      ? loadModelPills()[model]
      : undefined;
  const preference = (key: "toolsEnabled" | "codeToolsEnabled") => {
    const npuDefault = npuPillDefault(checkpoint, key);
    return (
      pillOverride(key) ??
      remembered?.[key] ??
      (npuDefault === undefined ? pillPreference(key) : npuDefault)
    );
  };
  return {
    deepResearchEnabled:
      !live.incognito &&
      live.permissionMode !== "full" &&
      !hasPinnedResearchConflict() &&
      (pillOverride("deepResearchEnabled") ??
        // Create image overrides a new chat's default, not a chat's own Research.
        (!createImageHoldsResearch() &&
          (remembered?.deepResearchEnabled ?? pillPreference("deepResearchEnabled")))),
    toolsEnabled: preference("toolsEnabled"),
    codeToolsEnabled: preference("codeToolsEnabled"),
  };
}

function restoredDeepResearch(state: ChatRuntimeStore): boolean {
  return (
    state.permissionMode !== "full" &&
    !isPillClampedOff(state, "deepResearchEnabled") &&
    !createImageHoldsResearch() &&
    !hasPinnedResearchConflict() &&
    pillPreference("deepResearchEnabled")
  );
}

function saveBool(key: string, value: boolean): void {
  persistSetting(key, value ? "true" : "false");
}

let savingSideEffect = false;

function saveSideEffectBool(key: string, value: boolean): void {
  savingSideEffect = true;
  try {
    saveBool(key, value);
  } finally {
    savingSideEffect = false;
  }
}

let storedPreserveThinking: boolean | null = null;

function notePreserveThinkingPreference(value: boolean): void {
  storedPreserveThinking = value;
}

export function resolvePreserveThinkingOnLoad(resp: {
  supports_preserve_thinking?: boolean | null;
  preserve_thinking_default?: boolean | null;
}): boolean {
  return storedPreserveThinking ?? preserveThinkingDefaultFromLoad(resp);
}

/** Without auto-compaction, an unanswered switch is left to the server. */
export function localPreserveThinkingField(
  state: RuntimeReasoningFields &
    Pick<
      ChatRuntimeStore,
      "supportsPreserveThinking" | "preserveThinking" | "autoCompactEnabled"
    >,
): { preserve_thinking?: boolean } {
  const { supportsPreserveThinking, autoCompactEnabled } = state;
  const preserveThinking = state.preserveThinking && !thinkingIsOff(state);
  const unanswered = storedPreserveThinking === null && preserveThinking;
  return supportsPreserveThinking && (autoCompactEnabled || !unanswered)
    ? { preserve_thinking: preserveThinking }
    : {};
}


export function normalizeSandboxLevel(raw: unknown): SandboxLevel {
  return raw === "low" ? "low" : "high";
}

export function loadSandboxLevel(): SandboxLevel {
  return normalizeSandboxLevel(readStorageValue(CHAT_SANDBOX_LEVEL_KEY));
}

function loadPermissionMode(): PermissionMode {
  return normalizeStoredPermissionMode(
    readStorageValue(CHAT_PERMISSION_MODE_KEY),
    loadOptionalBool(CHAT_CONFIRM_TOOL_CALLS_KEY),
  );
}

function savePermissionMode(mode: PermissionMode): void {
  rememberFullAccess(mode === "full");
  if (mode === "full") return;
  persistSetting(CHAT_PERMISSION_MODE_KEY, mode);
}

function rememberFullAccess(on: boolean): void {
  if (on) {
    writeStorageValue(CHAT_FULL_ACCESS_SAVED_KEY, "true");
  } else if (readStorageValue(CHAT_FULL_ACCESS_SAVED_KEY) !== null) {
    try {
      localStorage.removeItem(CHAT_FULL_ACCESS_SAVED_KEY);
    } catch {
      // Storage unavailable: nothing was saved either.
    }
  }
}

/** Duplicates LOGIN_MODE_HINT_KEY: login-client must not be read while this module loads. */
export const FULL_ACCESS_LOGIN_HINT_KEY = "unsloth.auth-login-mode.v1";

export function loadSavedFullAccess(): boolean {
  return (
    readStorageValue(CHAT_FULL_ACCESS_SAVED_KEY) === "true" &&
    readStorageValue(FULL_ACCESS_LOGIN_HINT_KEY) === null
  );
}

export function loadDefaultPermissionMode(): PermissionMode {
  return loadSavedFullAccess() ? "full" : loadPermissionMode();
}

export function settingsPermissionMode(
  live: PermissionMode,
  saved: PermissionMode,
  fullAccessAllowed: boolean,
): PermissionMode {
  const shown = live === "full" ? live : saved;
  return !fullAccessAllowed && shown === "full" ? "auto" : shown;
}

const INITIAL_FULL_ACCESS = loadSavedFullAccess();
const INITIAL_PERMISSION_MODE: PermissionMode = INITIAL_FULL_ACCESS ? "full" : loadPermissionMode();

function codeDeclinedOnEnteringFullAccess(state: ChatRuntimeStore): boolean {
  return state.permissionMode === "full"
    ? state.codeToolsDeclinedUnderFullAccess
    : false;
}

function modelMemory(state: ModelPage, checkpoint: string): PersistedInferenceParams {
  return (state.rememberParamsPerModel && state.paramsByModel[checkpoint]) || {};
}

export type InheritedParams = (live: ChatRuntimeStore, checkpoint: string, queuedThinking?: boolean) => InferenceParams;

function inheritedParams(sent: ChatRuntimeStore): InheritedParams {
  const chat = chatsBegunDuringLoad.get(threadScopedSettingsThreadId ?? "");
  const globalEdits = sent.rememberParamsPerModel ? null : { ...inferenceParamMutationVersions() };
  let defaults: ThreadScopedSettings | undefined;
  return (live, checkpoint, queuedThinking = live.reasoningEnabled) => {
    const cap = loadedContextFor(checkpoint) ?? undefined;
    const thinking = live.reasoningAlwaysOn || queuedThinking;
    const sampling = live.supportsReasoning
      ? resolveQwenThinkingParams(checkpoint, thinking, live.activeGgufVariant)
      : null;
    const recommended = {
      ...live.loadedSampling,
      maxTokens: cap ?? sent.params.maxTokens,
      ...sampling,
    };
    const own = getReplayedParams(
      sent.rememberParamsPerModel,
      rowsForQuant(live, sent.paramsByModel, checkpoint),
      { ...sent.params, ...recommendedValuesForPick(recommended, sent.activePresetSource, sent.presetEditedKeys) },
      checkpoint,
      true,
      cap,
    );
    defaults ??= chat?.resolved ?? newChatParams(chat?.state ?? sent, checkpoint);
    if (live.params.checkpoint !== checkpoint) return { ...own, ...defaults };
    const [before, now] = [modelMemory(sent, checkpoint), modelMemory(live, checkpoint)];
    const base = loadedModelParams(live.params);
    const otherMode: Partial<InferenceParams> | null =
      sampling && thinking !== (live.reasoningAlwaysOn || live.reasoningEnabled)
        ? resolveQwenThinkingParams(checkpoint, !thinking, live.activeGgufVariant)
        : null;
    const params = { ...base, maxTokens: live.params.maxTokens };
    for (const key of [...THREAD_SCOPED_PARAM_KEYS, "maxTokens" as const]) {
      const slider = editedSamplingKey(key);
      const held = slider && (sent.activePresetSource === "custom" || sent.presetEditedKeys.includes(slider));
      if (held || before[key] !== now[key] || sent.activePreset !== live.activePreset ||
          (otherMode && key in otherMode && base[key] === otherMode[key]) ||
          (globalEdits && globalEdits[key] !== inferenceParamMutationVersions()[key])) {
        setInferenceParam(params, key, own[key]);
      }
    }
    return { ...params, ...defaults };
  };
}

export function withChatOwnedSettings<T extends ChatRuntimeStore>(state: T): T & { inheritedParams: InheritedParams } {
  const owned: ThreadScopedSettings = {
    reasoningEnabled: state.reasoningEnabled,
    reasoningEffort: state.reasoningEffort,
  };
  for (const key of CLAMPED_PILL_KEYS) {
    owned[key] = readThreadScopedValue(state, key) === true;
  }
  if (threadScopedSettingsThreadId !== null) {
    restoreChatOwnedValues(threadScopedSettingsThreadId, owned);
  }
  Object.assign(owned, pausePillsForResearch(state, owned as Partial<ChatRuntimeStore>));
  // Unowned sampling stays unset so a new model's load supplies it.
  const params: Record<string, unknown> = { ...state.params };
  const typed = threadScopedSettingsThreadId === null ? typedForNewChat(state) : {};
  for (const key of THREAD_SCOPED_PARAM_KEYS) {
    if (key in typed) continue;
    if (firstSetThreadScopedValue(heldThreadScopedParamValue(key), threadScopedOverride(key)) === undefined) {
      params[key] = undefined;
    }
  }
  return { ...state, ...owned, params: params as unknown as T["params"], inheritedParams: inheritedParams(state) };
}

export function loadedModelParams(params: InferenceParams): InferenceParams {
  return paramsUnderChatValues?.checkpoint === params.checkpoint ? paramsUnderChatValues : params;
}

export function withLoadedModelOverrides<T extends ChatRuntimeStore>(run: T, live: T): T {
  if (run.deepResearchEnabled && isPillClampedOff(run, "deepResearchEnabled")) {
    run = withDeepResearchSpent(run);
  }
  const next: Record<string, unknown> = { ...run };
  for (const key of CLAMPED_PILL_KEYS) {
    next[key] = run[key] === true && !isPillClampedOff(run, key);
  }
  if (pinOwnsLiveReasoningEffort(run)) next.reasoningEffort = live.reasoningEffort;
  // Every load sets Think from the model, not the chat.
  next.reasoningEnabled = live.reasoningEnabled;
  const inherited = (run as { inheritedParams?: InheritedParams }).inheritedParams?.(live, live.params.checkpoint) ?? live.params;
  const params: Record<string, unknown> = { ...run.params, maxTokens: inherited.maxTokens };
  for (const key of THREAD_SCOPED_PARAM_KEYS) {
    if (params[key] === undefined) params[key] = inherited[key];
  }
  next.params = params;
  return next as T;
}

export function withModelMemory(
  settings: Pick<QueuedChatRunSettings, "params" | "inheritedParamKeys" | "inheritedParams" | "reasoningEnabled">,
  checkpoint: string,
): InferenceParams {
  const { params, inheritedParamKeys = [], inheritedParams, reasoningEnabled } = settings;
  const own = inheritedParams?.(useChatRuntimeStore.getState(), checkpoint, reasoningEnabled);
  return own ? { ...params, ...Object.fromEntries(inheritedParamKeys.map((key) => [key, own[key]])) } : params;
}

/** Read the level live: Full access survives a chat switch; codeToolsEnabled doesn't. */
export function codeToolsOn(
  state: Pick<
    ChatRuntimeStore,
    | "codeToolsEnabled"
    | "codeToolsDeclinedUnderFullAccess"
    | "permissionMode"
    | "supportsTools"
  > & { params: { checkpoint: string } },
): boolean {
  return (
    state.codeToolsEnabled ||
    (!state.codeToolsDeclinedUnderFullAccess &&
      state.permissionMode === "full" &&
      state.supportsTools &&
      !connectionOwnsCodeSandbox(state.params.checkpoint))
  );
}

/** Full access must not switch on a provider-hosted, billed sandbox. */
function connectionOwnsCodeSandbox(checkpoint: string): boolean {
  const parsed = parseExternalModelId(checkpoint);
  if (!parsed) return false;
  const provider = useExternalProvidersStore
    .getState()
    .providers.find((candidate) => candidate.id === parsed.providerId);
  return (
    !provider ||
    providerHostsCodeExecution(provider.providerType, provider.baseUrl, provider.apiType)
  );
}

function chatFullAccessPermissionPatch(
  state: ChatRuntimeStore,
  grants: ChatFullAccessGrants,
  threadId: string | null,
) {
  const permissions = withChatFullAccess(state, grants, threadId);
  return {
    permissionMode: permissions.permissionMode,
    bypassPermissions: permissions.bypassPermissions,
    confirmToolCalls: permissions.confirmToolCalls,
    chatFullAccessPreviousMode: permissions.chatFullAccessPreviousMode,
    deepResearchEnabled: permissions.deepResearchEnabled,
  };
}


function loadString(key: string, fallback: string): string {
  return readStorageValue(key) ?? fallback;
}

function saveString(key: string, value: string): void {
  persistSetting(key, value);
}

export function normalizeSpeculativeType(
  v: string | null | undefined,
): string | null {
  if (v == null) return null;
  const s = String(v).trim().toLowerCase();
  if (!s) return null;
  if (s === "auto" || s === "default") return "auto";
  // Same spellings as _LEGACY_SPEC_MODE_MAP "off"; Auto would re-send /load on every pick.
  if (s === "off" || s === "none" || s === "disable" || s === "disabled") {
    return "off";
  }
  if (s === "mtp" || s === "draft-mtp") return "mtp";
  if (s === "dspark" || s === "draft-dspark") return "dspark";
  if (s === "dflash" || s === "draft-dflash") return "dflash";
  if (s === "ngram" || s === "ngram-mod" || s === "ngram-simple") {
    return "ngram";
  }
  if (s === "mtp+ngram") return "mtp+ngram";
  if (s === "eagle3") return s;
  const parts = s
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  const hasMtp = parts.some((p) => p === "mtp" || p === "draft-mtp");
  const hasNgram = parts.some(
    (p) => p === "ngram" || p === "ngram-mod" || p === "ngram-simple",
  );
  if (hasMtp && hasNgram) return "mtp+ngram";
  if (hasMtp) return "mtp";
  if (hasNgram) return "ngram";
  return "auto";
}

export function resolveLoadedSpeculativeSettings(response: {
  speculative_type?: string | null;
  spec_draft_n_max?: number | null;
  spec_draft_model?: string | null;
}): {
  speculativeType: string | null;
  loadedSpeculativeType: string | null;
  specDraftNMax: number | null;
  loadedSpecDraftNMax: number | null;
  specDraftModel: string | null;
  loadedSpecDraftModel: string | null;
} {
  const loadedSpeculativeType = normalizeSpeculativeType(
    response.speculative_type,
  );
  const loadedSpecDraftNMax = response.spec_draft_n_max ?? null;
  const loadedSpecDraftModel = response.spec_draft_model ?? null;
  return {
    speculativeType: loadedSpeculativeType,
    loadedSpeculativeType,
    specDraftNMax: loadedSpecDraftNMax,
    loadedSpecDraftNMax,
    specDraftModel: loadedSpecDraftModel,
    loadedSpecDraftModel,
  };
}

export function readPersistedSpeculativeType(): string {
  const raw = loadString(CHAT_SPECULATIVE_TYPE_KEY, "auto");
  return PERSISTED_SPEC_MODES.has(raw) ? raw : "auto";
}

export function saveSpeculativeType(value: string | null): void {
  if (value && PERSISTED_SPEC_MODES.has(value)) {
    persistLoadDerivedSetting(
      CHAT_SPECULATIVE_TYPE_KEY,
      value,
      useChatRuntimeStore.getState().speculativeType === value,
    );
  }
}

export function readPersistedGpuMemoryMode(): "auto" | "manual" {
  return loadString(CHAT_GPU_MEMORY_MODE_KEY, "auto") === "manual" ? "manual" : "auto";
}

export function saveGpuMemoryMode(value: "auto" | "manual"): void {
  persistLoadDerivedSetting(
    CHAT_GPU_MEMORY_MODE_KEY,
    value,
    useChatRuntimeStore.getState().gpuMemoryMode === value,
  );
}

/** Only non-diffusion GGUF: others report "auto" and must not clobber the preference. */
export function persistGpuMemoryModeOnLoad(
  resp: { is_gguf?: boolean; is_diffusion?: boolean },
  mode: "auto" | "manual",
): void {
  if (resp.is_gguf && !resp.is_diffusion) saveGpuMemoryMode(mode);
}

export { GPU_LAYERS_AUTO } from "../lib/gpu-placement";

function largestRemainder(shares: number[], total: number): number[] {
  const out = shares.map((x) => Math.floor(x));
  let rem = total - out.reduce((a, b) => a + b, 0);
  const byFrac = shares
    .map((x, i) => ({ i, frac: x - Math.floor(x) }))
    .sort((a, b) => b.frac - a.frac);
  for (let k = 0; rem > 0 && k < byFrac.length; k++, rem--) out[byFrac[k].i] += 1;
  return out;
}

export function distributeByWeight(total: number, weights: number[]): number[] {
  if (weights.length === 0) return [];
  const t = Math.max(0, Math.floor(total));
  const sum = weights.reduce((a, b) => a + b, 0);
  const w = sum > 0 ? weights : weights.map(() => 1);
  const wSum = w.reduce((a, b) => a + b, 0);
  return largestRemainder(
    w.map((x) => (t * x) / wSum),
    t,
  );
}

// llama.cpp honors counts exactly only when gpu_layers == sum(counts).
export function rebalanceSplit(
  total: number,
  counts: number[],
  index: number,
  value: number,
): number[] {
  const v = Math.max(0, Math.min(value, total));
  const out = counts.slice();
  const otherIdx = counts.map((_, i) => i).filter((i) => i !== index);
  if (otherIdx.length === 0) {
    out[index] = total;
    return out;
  }
  out[index] = v;
  const dist = distributeByWeight(
    total - v,
    otherIdx.map((i) => counts[i]),
  );
  otherIdx.forEach((i, k) => (out[i] = dist[k]));
  return out;
}

export function reconcilePersistedGpuIds(
  ids: number[] | null,
  savedIndexKind?: GpuIndexKind | null,
  forDiffusion = false,
  forGguf = false,
): number[] | null {
  return reconcilePersistedGpuSelection(
    ids,
    savedIndexKind,
    forDiffusion,
    forGguf,
  ).ids;
}

export function reconcilePersistedGpuSelection(
  ids: number[] | null,
  savedIndexKind?: GpuIndexKind | null,
  forDiffusion = false,
  forGguf = false,
): ReconciledGpuSelection {
  return reconcileCachedGpuSelection(ids, savedIndexKind, forDiffusion, forGguf);
}

export function requestedGpuIdsFromResponse(resp: {
  gpu_ids?: number[] | null;
  requested_gpu_ids?: number[] | null;
}): number[] | null {
  return Object.prototype.hasOwnProperty.call(resp, "requested_gpu_ids")
    ? (resp.requested_gpu_ids ?? null)
    : (resp.gpu_ids ?? null);
}

export function loadedGpuMemoryFields(resp: {
  engine?: InferenceEngineId;
  is_gguf?: boolean;
  is_diffusion?: boolean;
  gpu_memory_mode?: "auto" | "manual";
  gpu_layers?: number;
  cpu_fallback_reason?: CpuFallbackReason | null;
  n_cpu_moe?: number;
  tensor_split?: number[] | null;
  n_layers?: number | null;
  n_moe_layers?: number;
  gpu_ids?: number[] | null;
  requested_gpu_ids?: number[] | null;
  diffusion_requested_ngl?: number | null;
}) {
  // Non-GGUF responses still say gpu_memory_mode "auto"; gate on is_gguf.
  if (!resp.is_gguf) {
    const managed = isManagedEngineId(resp.engine);
    const gpuIds = managed
      ? (requestedGpuIdsFromResponse(resp) ?? resp.gpu_ids ?? [0])
      : null;
    const indexKind = managed
      ? cachedPinnableGpuIndexKind() === "cuda_device"
        ? ("cuda_device" as const)
        : ("physical" as const)
      : null;
    return {
      selectedGpuIds: gpuIds,
      selectedGpuIndexKind: indexKind,
      loadedGpuIds: gpuIds,
      loadedGpuIndexKind: indexKind,
      loadedGpuMemoryMode: null,
      loadedCpuFallback: false,
      gpuLayers: GPU_LAYERS_AUTO,
      loadedGpuLayers: null,
      nCpuMoe: 0,
      loadedNCpuMoe: null,
      splitRatio: null,
      loadedSplitRatio: null,
      ggufLayerCount: null,
      moeLayerCount: null,
    };
  }
  const mode = resp.gpu_memory_mode ?? "auto";
  const hydratePlacementControls = shouldHydrateGpuPlacementControls(
    resp.cpu_fallback_reason,
  );
  const reportedGpuIds = requestedGpuIdsFromResponse(resp);
  const gpuIndexKind =
    reportedGpuIds == null
      ? null
      : cachedPinnableGpuIndexKind(resp.is_diffusion === true);
  // Don't adopt a known non-physical numeric id; keep the pin while cache is cold.
  const gpuIds =
    reportedGpuIds != null && gpuIndexKind !== null ? reportedGpuIds : null;
  // A shim without --ngl reports Auto while the backend holds the split.
  const droppedSplit = recoverDroppedDiffusionSplit(
    resp.is_diffusion,
    mode,
    resp.diffusion_requested_ngl,
  );
  const manualKnobs =
    mode === "manual"
      ? {
          loadedGpuLayers: resp.gpu_layers ?? null,
          loadedNCpuMoe: resp.n_cpu_moe ?? null,
          loadedSplitRatio: resp.tensor_split ?? null,
          ...(hydratePlacementControls
            ? {
                gpuLayers: resp.gpu_layers ?? GPU_LAYERS_AUTO,
                nCpuMoe: resp.n_cpu_moe ?? 0,
                splitRatio: resp.tensor_split ?? null,
              }
            : {}),
        }
      : {
          loadedGpuLayers: null,
          loadedNCpuMoe: null,
          loadedSplitRatio: null,
          ...(resp.is_diffusion
            ? droppedSplit != null
              ? { gpuLayers: droppedSplit }
              : {}
            : { gpuLayers: GPU_LAYERS_AUTO }),
          nCpuMoe: 0,
          splitRatio: null,
        };
  return {
    // A diffusion GGUF reporting "auto" used defaults; keep the manual preference.
    ...(hydratePlacementControls
      ? resp.is_diffusion && mode !== "manual"
        ? droppedSplit != null
          ? { gpuMemoryMode: "manual" as const }
          : {}
        : { gpuMemoryMode: mode }
      : {}),
    loadedGpuMemoryMode: mode,
    loadedCpuFallback: isCpuFallbackReason(resp.cpu_fallback_reason),
    ggufLayerCount: resp.n_layers ?? null,
    moeLayerCount: resp.n_moe_layers ?? null,
    selectedGpuIds: gpuIds,
    selectedGpuIndexKind: gpuIds == null ? null : (gpuIndexKind ?? null),
    loadedGpuIds: gpuIds,
    loadedGpuIndexKind: gpuIds == null ? null : (gpuIndexKind ?? null),
    ...manualKnobs,
  };
}

export {
  hasGgufSource,
  isDownloadableHubRepo,
  isLocalModelPath,
  wantsDownloadManagerStaging,
} from "../utils/model-download-staging";

type ContextUsageSnapshot = {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  recountedTokens?: number;
  // Studio tool loops only: context contents (totalTokens re-counts earlier passes' output).
  contextTokens?: number;
  cachedTokens: number;
  cacheWriteTokens?: number;
  modelId?: string;
  reasoningKey?: string;
  estimated?: boolean;
};

type ThreadRunOwner = {
  owner: () => void;
  local: boolean;
};

type ToolStatusEntry = {
  status: string;
  startedAt: number;
  owner?: () => void;
};

export type LoadedModelSummary = { id: string; quant?: string | null; checkpoint?: string };

export type FailedModelLoad = {
  id: string;
  displayName?: string;
  meta: ModelSelectorChangeMeta;
};

type NewChatModel = {
  modelId: string;
  ggufVariant: string | null;
  loadId: string | null;
  nativePathToken: string | null;
  nativePathExpiresAtMs: number | null;
};

const NO_NEW_CHAT_MODEL: NewChatModel = {
  modelId: "",
  ggufVariant: null,
  loadId: null,
  nativePathToken: null,
  nativePathExpiresAtMs: null,
};

type ChatRuntimeStore = {
  settingsHydrated: boolean;
  threadScopedSettingsPending: boolean;
  params: InferenceParams;
  paramsByModel: Record<string, PersistedInferenceParams>;
  rememberParamsPerModel: boolean;
  customPresets: Preset[];
  activePreset: string;
  activePresetSource: ChatPresetSource;
  // A preset from another tab, whose catalog may differ; never persist as model memory.
  receivedPreset: PersistedInferenceParams | null;
  presetEditedKeys: RecommendedSamplingKey[];
  models: ChatModelRow[];
  loras: ChatLoraSummary[];
  loraRefresh: number;
  loraInventorySettled: boolean;
  runningByThreadId: Record<string, boolean>;
  localRunByThreadId: Record<string, boolean>;
  runOwnerByThreadId: Record<string, ThreadRunOwner[]>;
  cancelByThreadId: Record<string, () => void>;
  serverCancelByThreadId: Record<string, (() => void)[]>;
  autoTitle: boolean;
  hfToken: string;
  modelsError: string | null;
  lastModelLoadError: string | null;
  failedModelLoad: FailedModelLoad | null;
  activeGgufVariant: string | null;
  newChatModel: NewChatModel;
  chatOwnsModel: boolean;
  residentCheckpoint: string | null | undefined;
  loadedModels: LoadedModelSummary[];
  activeModelIsLocal: boolean;
  loadedSampling: SavedSampling | null;
  loadedContextLength: number | null;
  maxContextLength: number | null;
  nativeContextLength: number | null;
  loadedEngine: InferenceEngineId;
  loadedEnginePrecision: NonNullable<InferenceParams["enginePrecision"]>;
  loadedEngineParallelism: NonNullable<InferenceParams["engineParallelism"]>;
  loadedEngineLaunch: EngineLaunchFields;
  loadedIsGguf: boolean | null;
  loadedIsMlx: boolean | null;
  /** Null means the backend did not answer, not false. */
  loadedContextEnforced: boolean | null;
  loadedContextUnboundedWhenBatched: boolean;
  loadedParallelSlots: number | null;
  loadedEffectiveNBatch: number | null;
  loadedEffectiveNUbatch: number | null;
  loadedNpuContextFit: number | null;
  loadedContextBudget: number | null;
  modelRequiresTrustRemoteCode: boolean;
  supportsReasoning: boolean;
  reasoningAlwaysOn: boolean;
  codexFastMode: boolean;
  setCodexFastMode: (enabled: boolean) => void;
  resetDraftChatSettings: () => void;
  reasoningEnabled: boolean;
  lastOpenRouterChosenModel: string | null;
  reasoningStyle: ReasoningStyle;
  reasoningEffort: ReasoningEffort;
  supportsReasoningOff: boolean;
  reasoningEffortLevels: readonly ReasoningEffort[];
  reasoningEffortDefault: ReasoningEffort | null;
  supportsPreserveThinking: boolean;
  preserveThinking: boolean;
  supportsTools: boolean;
  supportsBuiltinWebSearch: boolean;
  supportsBuiltinCodeExecution: boolean;
  supportsBuiltinImageGeneration: boolean;
  supportsBuiltinWebFetch: boolean;
  keepModelsLoaded: boolean;
  localImageModelReady: boolean;
  localVideoModelReady: boolean;
  toolsEnabled: boolean;
  codeToolsEnabled: boolean;
  codeToolsDeclinedUnderFullAccess: boolean;
  deepResearchEnabled: boolean;
  pillsUnderResearch: ModelPills | null;
  researchWebsitePolicy: ResearchWebsitePolicy;
  researchModelTimeoutSeconds: number;
  researchMcpSources: ResearchMcpSource[];
  collapseHtmlArtifacts: boolean;
  allowArtifactNetworkAccess: boolean;
  searchImages: boolean;
  mcpEnabledForChat: boolean;
  mcpChatServerIds?: string[];
  mcpChatEpoch: number;
  /** The shown project's own apps: null if it has none, undefined until read. */
  projectMcpServerIds: string[] | null | undefined;
  selectMcpServers: (ids: string[]) => void;
  includeMcpServer: (id: string) => boolean;
  ragEnabled: boolean;
  ragPanelHidden: boolean;
  ragPanelFileCount: number;
  ragSource: RagSource;
  projectAttachmentTarget: ProjectAttachmentTarget;
  projectAttachmentTargetByThread: Record<string, ProjectAttachmentTarget>;
  ragMode: RagMode;
  ragTopK: number;
  ragAutoInject: RagAutoInject;
  ragAutoInjectMinScore: number;
  ragOcrScanned: boolean;
  ragCaptionFigures: boolean;
  confirmToolCalls: boolean;
  /** No confirmation gate and no python/terminal sandbox; secrets are still stripped. */
  bypassPermissions: boolean;
  permissionMode: PermissionMode;
  chatPermissionChoiceVersion: number;
  chatFullAccessPreviousMode: Exclude<PermissionMode, "full"> | null;
  /** Memory only: never saved to defaults, thread snapshots or browser storage. */
  chatFullAccessGrants: ChatFullAccessGrants;
  chatFullAccessPendingRunId: string | null;
  chatFullAccessThreadByRunId: Record<string, string>;
  sandboxLevel: SandboxLevel;
  bypassConfirmOpen: boolean;
  alwaysAllowToolsBySession: Map<string, Map<string, string>>;
  /**
   * Calls paused for allow/deny, keyed by scoped frontend tool-call id. `approvalId` and
   * `sessionId` resolve the exact call; `autoAllowKey` scopes "Always allow" per chat; `threadId`
   * names the asking chat ("" for a run with no saved chat yet). Backend-gated local calls only.
   */
  toolConfirmations: Record<
    string,
    {
      approvalId: string;
      sessionId: string;
      autoAllowKey: string;
      threadId: string;
      imageDisclosure?: ImageDisclosure;
      runId?: string;
      computerUse?: ComputerUseAsk;
      /** Only a card naming this tool may ask or answer. */
      toolName?: string;
      sandboxPaths?: SandboxPaths;
      mcpConnection?: string;
      quoted?: boolean;
      paidPicture?: PaidPicture;
      rememberedApproval?: "pending" | "retry" | "gone";
    }
  >;
  toolNetworkRequests: Record<string, NetworkRequest>;
  webFetchToolsEnabled: boolean;
  /** A list: unresolved threads share "__default", so one clear must not remove a sibling. */
  toolStatusByThreadId: Record<string, ToolStatusEntry[]>;
  toolLiveOutput: Record<string, string>;
  toolFullOutput: Record<string, string>;
  generatingStatus: string | null;
  autoHealToolCalls: boolean;
  nudgeToolCalls: boolean;
  deduplicateToolCalls: boolean;
  autoCompactEnabled: boolean;
  autoCompactPercent: number;
  autoCompactPercentByModel: Record<string, number>;
  chatAutoCompactPercent: number | null;
  chatAutoCompactThreadId: string | null;
  keepRunningWhenTabClosed: boolean;
  maxToolCallsPerMessage: number;
  toolCallTimeout: number;
  kvCacheDtype: string | null;
  mlxKvQuant: MlxKvQuant | null;
  loadedMlxKvQuantRequested: MlxKvQuant | null;
  mlxKvQuantReason: string | null;
  chatTemplateOverrideReason: string | null;
  mlxKvQuantNote: string | null;
  mlxInt8Prefill: boolean;
  loadedMlxInt8PrefillRequested: boolean;
  mlxAnePrefill: boolean;
  loadedMlxAnePrefillRequested: boolean;
  mlxFastVerify: boolean;
  loadedMlxFastVerifyRequested: boolean;
  mlxPreserveDtype: boolean;
  loadedMlxPreserveDtype: boolean;
  npuPowerMode: NpuPowerMode | null;
  npuPrefillChunkLen: number | null;
  npuImgPreResize: number | null;
  mlxPleOffload: MlxOffload;
  mlxExpertOffload: MlxOffload;
  loadedMlxPleOffloadRequested: MlxOffload;
  loadedMlxExpertOffloadRequested: MlxOffload;
  loadedMlxPleOffload: number | null;
  loadedMlxExpertOffload: number | null;
  mlxPleOffloadReason: string | null;
  mlxExpertOffloadReason: string | null;
  loadedMlxOffloadDiskBytes: number | null;
  loadedKvCacheDtype: string | null;
  loadedEffectiveKvCacheDtype: string | null;
  speculativeType: string | null;
  loadedSpeculativeType: string | null;
  specFallbackReason: string | null;
  mmprojFallbackReason: MmprojFallbackReason | null;
  loadedPlacement: LoadedPlacement | null;
  specDrafterKind: string | null;
  specDraftNMax: number | null;
  loadedSpecDraftNMax: number | null;
  specDraftModel: string | null;
  loadedSpecDraftModel: string | null;
  /**
   * User reply-width override, for either backend (null = server default): llama-server's
   * --parallel slots on GGUF, replies decoded together on MLX. Never re-seeded from an echo: the
   * resolved count would pin a blank control.
   */
  nParallel: number | null;
  loadedNParallel: number | null;
  reasoningBudget: number;
  loadedReasoningBudget: number | null;
  loadedReasoningBudgetRequested: number | null;
  reasoningBudgetMessage: string;
  loadedReasoningBudgetMessage: string | null;
  loadedReasoningBudgetMessageRequested: string | null;
  nBatch: number | null;
  loadedNBatch: number | null;
  loadedLlamaExtraArgs: string[] | null;
  nUbatch: number | null;
  loadedNUbatch: number | null;
  specDraftCacheDtype: string | null;
  loadedSpecDraftCacheDtype: string | null;
  loadMode: string | null;
  loadedLoadMode: string | null;
  ctxCheckpoints: number | null;
  loadedCtxCheckpoints: number | null;
  cacheRam: number | null;
  loadedCacheRam: number | null;
  engramPrecision: string | null;
  loadedEngramPrecision: string | null;
  tensorParallel: boolean;
  loadedTensorParallel: boolean | null;
  loadedDisableVision: boolean | null;
  disableVision: boolean;
  loadedVisionDisabledByUser: boolean | null;
  loadedVisionNeedsGpu: boolean;
  gpuMemoryMode: "auto" | "manual";
  loadedGpuMemoryMode: "auto" | "manual" | null;
  loadedCpuFallback: boolean;
  /** Manual mode: -1 = Auto (--fit); >= model layer count = all. */
  gpuLayers: number;
  loadedGpuLayers: number | null;
  nCpuMoe: number;
  loadedNCpuMoe: number | null;
  splitRatio: number[] | null;
  loadedSplitRatio: number[] | null;
  /** GGUF block_count; manual ceiling is this + 1 (output layer). */
  ggufLayerCount: number | null;
  moeLayerCount: number | null;
  selectedGpuIds: number[] | null;
  selectedGpuIndexKind: GpuIndexKind | null;
  loadedGpuIds: number[] | null;
  loadedGpuIndexKind: GpuIndexKind | null;
  expandQuantizations: boolean;
  showAllQuantizations: boolean;
  showMemoryBar: boolean;
  pickerExpandLoaded: boolean;
  pickerMonochromeIcons: boolean;
  fitOnDeviceOnly: boolean;
  loadedIsMultimodal: boolean;
  loadedIsDiffusion: boolean;
  activeDiffusionCanvasByThreadId: Record<string, DiffusionCanvasFrame>;
  liveGenerationByThreadId: Record<string, LiveGenerationProgress>;
  customContextLength: number | null;
  loadedCustomContextLength: number | null;
  defaultChatTemplate: string | null;
  chatTemplateOverride: string | null;
  loadedChatTemplateOverride: string | null;
  activeThreadId: string | null;
  activeThreadEpoch: number;
  queuedSettingsEpoch: number;
  activeProjectId: string | null;
  /** Moves when an unsent chat is given up, so files still being read for it are dropped. */
  draftEpoch: number;
  /** Memory only, never studio.db: a refresh always exits incognito. */
  incognito: boolean;
  /** Unsent chats with memory off: "" is the new chat, else a comparison's pair id. */
  draftMemoryOff: readonly string[];
  settingsPanelOpen: boolean;
  editingMessageId: string | null;
  pendingAudioBase64: string | null;
  pendingAudioName: string | null;
  pendingImageEditReference: PendingImageEditReference | null;
  contextUsage: ContextUsageSnapshot | null;
  contextUsageByThreadId: Record<string, ContextUsageSnapshot>;
  externalContextWindows: Record<string, { window: number; displayOnly: boolean }>;
  modelLoading: boolean;
  loadingModelPick: (LoadingModelPick & { selectionSuperseded: boolean }) | null;
  localPick: LocalPick | null;
  activeLoadId: string | null;
  activeNativePathToken: string | null;
  activeNativePathExpiresAtMs: number | null;
  voiceMode: VoiceMode;
  selectedVoiceModelId: string;
  selectedVoiceVariant: string;
  selectedVoiceId: string;
  selectedSttModelId: string;
  selectedSttVariant: string;
  /** "id" or "id:variant", as the detector routes take it. */
  selectedVadModelId: string;
  vadSlotLoaded: boolean;
  sttSlotLoaded: boolean;
  voiceSlotLoading: boolean;
  voiceSlotLoaded: boolean;
  voiceTranscribing: boolean;
  voiceHearing: boolean;
  voiceOrbState: VoiceOrbState | null;
  voiceOrbCollapsed: boolean;
  ensureVoiceSlotLoaded: (() => Promise<boolean>) | null;
  setEnsureVoiceSlotLoaded: (fn: (() => Promise<boolean>) | null) => void;
  hydratePersistedSettings: () => Promise<void>;
  beginModelLoading: (phase?: ModelLifecyclePhase) => ModelLifecycleLease | null;
  endModelLoading: (lease: ModelLifecycleLease) => void;
  setLoadingModelPick: (pick: LoadingModelPick | null) => void;
  clearLoadingModelPick: (expected: LoadingModelPick) => void;
  setVoiceMode: (mode: VoiceMode) => void;
  setSelectedVoiceModelId: (id: string, variant?: string) => void;
  setSelectedVoiceId: (id: string) => void;
  setSelectedSttModelId: (id: string, variant?: string) => void;
  setSelectedVadModelId: (id: string) => void;
  setVadSlotLoaded: (loaded: boolean) => void;
  setSttSlotLoaded: (loaded: boolean) => void;
  setVoiceSlotLoading: (loading: boolean) => void;
  setVoiceSlotLoaded: (loaded: boolean) => void;
  setVoiceTranscribing: (transcribing: boolean) => void;
  setVoiceHearing: (hearing: boolean) => void;
  setVoiceOrbState: (state: VoiceOrbState | null) => void;
  setVoiceOrbCollapsed: (collapsed: boolean) => void;
  setModelRequiresTrustRemoteCode: (required: boolean) => void;
  setParams: (
    params: InferenceParams,
    options?: {
      persist?: boolean;
      trackQueuedSettings?: boolean;
      minPChoiceEdited?: boolean;
      fromModelDefaults?: boolean;
      ggufVariant?: string | null;
      fromThinkingMode?: boolean;
      maxTokensCap?: number;
      migrateOwnedGlobalQwenDefaults?: boolean;
      fromPreset?: boolean;
      pinsSampling?: boolean;
    },
  ) => void;
  setCustomPresets: (presets: Preset[]) => void;
  setActivePreset: (name: string) => void;
  setActivePresetSource: (
    source: ChatPresetSource,
    editedKey?: RecommendedSamplingKey,
  ) => void;
  releasePresetEditedKeys: (keys: readonly string[]) => void;
  setModels: (models: ChatModelRow[]) => void;
  setLoras: (loras: ChatLoraSummary[]) => void;
  setThreadRunning: (
    threadId: string,
    running: boolean,
    options?: { local?: boolean; owner?: () => void },
  ) => void;
  adoptDefaultThreadRun: (threadId: string) => void;
  runKeyForOwner: (fallbackKey: string, owner: () => void) => string;
  registerThreadCancel: (threadId: string, cancel: () => void) => void;
  clearThreadCancel: (threadId: string, cancel?: () => void) => void;
  registerThreadServerCancel: (threadId: string, cancel: () => void) => void;
  clearThreadServerCancel: (threadId: string, cancel?: () => void) => void;
  setAutoTitle: (enabled: boolean) => void;
  setHfToken: (token: string) => void;
  setModelsError: (error: string | null) => void;
  setLastModelLoadError: (error: string | null) => void;
  setFailedModelLoad: (failed: FailedModelLoad | null) => void;
  setCheckpoint: (
    modelId: string,
    ggufVariant?: string | null,
    options?: {
      trackQueuedSettings?: boolean;
      persist?: boolean;
      maxTokensCap?: number;
      pickedInChat?: boolean;
    },
  ) => void;
  setActiveThreadId: (
    threadId: string | null,
    options?: { draftMaterialized?: boolean; fromDraft?: boolean },
  ) => void;
  applyThreadScopedSettings: (
    threadId: string | null,
    settings: ThreadScopedSettings | null,
    options?: { fromRemote?: boolean; temporary?: boolean },
  ) => void;
  giveUpDraft: () => void;
  setActiveProjectId: (projectId: string | null) => void;
  setProjectMcpServers: (projectId: string, ids: string[] | null, draftEpoch: number | null) => void;
  setIncognito: (incognito: boolean) => void;
  setDraftMemoryOff: (off: boolean, pairId?: string) => void;
  setSettingsPanelOpen: (open: boolean) => void;
  setEditingMessageId: (id: string | null) => void;
  clearCheckpoint: (options?: { persist?: boolean; preserveChatRuns?: boolean }) => void;
  setReasoningEnabled: (
    enabled: boolean,
    options?: { persist?: boolean },
  ) => void;
  setRememberedParamsForModel: (
    modelId: string,
    patch: PersistedInferenceParams,
  ) => void;
  beginForgetRememberedSampling: (modelId: string) => void;
  forgetRememberedSamplingForModel: (
    modelId: string,
    forgotten?: Partial<Record<string, number>> | null,
  ) => void;
  returnForgottenSamplingToModel: (
    modelId: string,
    forgotten: Partial<Record<string, number>>,
    recommendFor: (reasoningEnabled: boolean) => Partial<InferenceParams>,
  ) => Promise<void>;
  setLastOpenRouterChosenModel: (chosen: string | null) => void;
  setReasoningStyle: (style: ReasoningStyle) => void;
  setReasoningEffort: (effort: ReasoningEffort) => void;
  setPreserveThinking: (value: boolean) => void;
  setToolsEnabled: (enabled: boolean, options?: { persist?: boolean }) => void;
  setKeepModelsLoaded: (keep: boolean) => void;
  setLocalMediaModelsReady: (ready: { image: boolean; video: boolean }) => void;
  setCodeToolsEnabled: (enabled: boolean) => void;
  setDeepResearchEnabled: (enabled: boolean, options?: { remember?: boolean }) => void;
  setResearchWebsitePolicy: (policy: ResearchWebsitePolicy) => void;
  setResearchModelTimeoutSeconds: (seconds: number) => void;
  setResearchMcpSources: (sources: ResearchMcpSource[]) => void;
  setCollapseHtmlArtifacts: (enabled: boolean) => void;
  setAllowArtifactNetworkAccess: (enabled: boolean) => void;
  setSearchImages: (enabled: boolean) => void;
  setMcpEnabledForChat: (enabled: boolean) => void;
  setConfirmToolCalls: (enabled: boolean) => void;
  setBypassPermissions: (enabled: boolean) => void;
  setPermissionMode: (mode: PermissionMode) => void;
  setDefaultPermissionMode: (mode: PermissionMode) => void;
  grantChatFullAccess: (grant: ChatFullAccessGrant) => void;
  adoptChatFullAccessRun: (runId: string, threadId: string) => void;
  clearUnadoptedChatFullAccessRun: (runId: string) => void;
  clearChatFullAccessGrants: () => void;
  setSandboxLevel: (level: SandboxLevel) => void;
  setBypassConfirmOpen: (open: boolean) => void;
  allowToolAlways: (sessionId: string, toolName: string, connection?: string) => void;
  forgetToolsAllowed: (toolPrefix: string) => void;
  setToolConfirmation: (
    toolCallId: string,
    approvalId: string,
    sessionId: string,
    autoAllowKey: string,
    threadId: string,
    imageDisclosure?: ImageDisclosure,
    runId?: string,
    computerUse?: ComputerUseAsk,
    toolName?: string,
    sandboxPaths?: SandboxPaths,
    mcpConnection?: string,
    quoted?: boolean,
    paidPicture?: PaidPicture,
  ) => void;
  clearToolConfirmation: (toolCallId: string) => void;
  setToolNetworkRequest: (
    toolCallId: string,
    request: NetworkRequest | null,
    requestId?: string,
  ) => void;
  setWebFetchToolsEnabled: (enabled: boolean) => void;
  setRagEnabled: (enabled: boolean) => void;
  setRagPanelHidden: (hidden: boolean) => void;
  setRagPanelFileCount: (count: number) => void;
  setRememberParamsPerModel: (enabled: boolean) => void;
  setRagSource: (source: RagSource) => void;
  setProjectAttachmentTarget: (target: ProjectAttachmentTarget) => void;
  setThreadProjectAttachmentTarget: (
    threadId: string | null,
    target: ProjectAttachmentTarget,
  ) => void;
  adoptPendingProjectAttachmentTarget: (threadId: string, claim?: number) =>
    void;
  clearPendingProjectAttachmentTarget: () => void;
  setRagMode: (mode: RagMode) => void;
  setRagTopK: (topK: number) => void;
  setRagAutoInject: (value: RagAutoInject) => void;
  setRagAutoInjectMinScore: (score: number) => void;
  setRagOcrScanned: (enabled: boolean) => void;
  setRagCaptionFigures: (enabled: boolean) => void;
  setToolStatus: (
    threadId: string,
    status: string | null,
    owner?: () => void,
  ) => void;
  appendToolLiveOutput: (toolCallId: string, text: string) => void;
  clearToolLiveOutput: (toolCallId?: string) => void;
  setToolFullOutput: (toolCallId: string, text: string) => void;
  clearToolFullOutput: (toolCallId: string) => void;
  setGeneratingStatus: (status: string | null) => void;
  setActiveDiffusionCanvas: (
    threadId: string | null,
    canvas: DiffusionCanvasFrame,
  ) => void;
  clearActiveDiffusionCanvasForThread: (threadId: string | null) => void;
  setLivePrefill: (threadId: string | null, prefill: LivePrefillProgress) => void;
  setLiveDecode: (threadId: string | null, decode: LiveDecodeProgress) => void;
  setLiveCompacting: (threadId: string | null, compacting: boolean) => void;
  setLiveStarting: (threadId: string | null, starting: boolean) => void;
  clearLiveGenerationForThread: (threadId: string | null) => void;
  settleLiveGeneration: (threadId: string | null) => void;
  setAutoHealToolCalls: (enabled: boolean) => void;
  setNudgeToolCalls: (enabled: boolean) => void;
  setDeduplicateToolCalls: (enabled: boolean) => void;
  setAutoCompactEnabled: (enabled: boolean) => void;
  setAutoCompactPercent: (percent: number) => void;
  setModelAutoCompactPercent: (model: string, percent: number) => void;
  setChatAutoCompactPercent: (
    percent: number | null,
    options?: { persist?: boolean },
  ) => void;
  setKeepRunningWhenTabClosed: (enabled: boolean) => void;
  setMaxToolCallsPerMessage: (value: number) => void;
  setToolCallTimeout: (value: number) => void;
  setGpuMemoryMode: (mode: "auto" | "manual") => void;
  setGpuLayers: (value: number) => void;
  setNCpuMoe: (value: number) => void;
  setSplitRatio: (value: number[] | null) => void;
  setSelectedGpuIds: (
    ids: number[] | null,
    indexKind?: GpuIndexKind | null,
  ) => void;
  setExpandQuantizations: (value: boolean) => void;
  setShowAllQuantizations: (value: boolean) => void;
  setShowMemoryBar: (value: boolean) => void;
  setPickerExpandLoaded: (value: boolean) => void;
  setPickerMonochromeIcons: (value: boolean) => void;
  setFitOnDeviceOnly: (value: boolean) => void;
  setPendingAudio: (base64: string, name: string) => void;
  clearPendingAudio: () => void;
  setPendingImageEditReference: (
    reference: PendingImageEditReference | null,
  ) => void;
  clearPendingImageEditReference: () => void;
  setContextUsage: (usage: ChatRuntimeStore["contextUsage"]) => void;
  setThreadContextUsage: (
    threadId: string,
    usage: ContextUsageSnapshot | null,
  ) => void;
  setExternalContextWindow: (checkpoint: string, window: number | null, displayOnly: boolean) => void;
};

type PersistedChatSettings = Awaited<
  ReturnType<typeof loadChatSettingsWithLegacyImport>
>["settings"];
type PersistedInferenceParams = NonNullable<
  PersistedChatSettings["inferenceParams"]
>;
type ScalarSettingKey =
  | "autoTitle"
  | "rememberParamsPerModel"
  | "reasoningEffort"
  | "preserveThinking"
  | "collapseHtmlArtifacts"
  | "allowArtifactNetworkAccess"
  | "searchImages"
  | "autoHealToolCalls"
  | "nudgeToolCalls"
  | "deduplicateToolCalls"
  | "autoCompactEnabled"
  | "autoCompactPercent"
  | "autoCompactPercentByModel"
  | "keepRunningWhenTabClosed"
  | "maxToolCallsPerMessage"
  | "toolCallTimeout"
  | "reasoningEnabled"
  | "toolsEnabled"
  | "codeToolsEnabled"
  | "webFetchToolsEnabled"
  | "deepResearchEnabled"
  | "researchWebsitePolicy"
  | "researchMcpSources"
  | "researchModelTimeoutSeconds"
  | "mcpEnabledForChat"
  | "mcpChatServerIds"
  | "confirmToolCalls"
  | "permissionMode"
  | "sandboxLevel"
  | "ragSource"
  | "ragMode"
  | "ragTopK"
  | "ragAutoInject"
  | "ragAutoInjectMinScore"
  | "ragOcrScanned"
  | "ragCaptionFigures"
  | "expandQuantizations"
  | "showAllQuantizations"
  | "fitOnDeviceOnly"
  | "speculativeType"
  | "gpuMemoryMode";

type PresetHydrationVersions = {
  customPresets: number;
  activePreset: number;
  activePresetSource: number;
};

type SettingsHydrationVersions = {
  inferenceParams: Record<PersistedInferenceParamKey, number>;
  scalarSettings: Record<ScalarSettingKey, number>;
  presets: PresetHydrationVersions;
};

const SCALAR_SETTING_KEYS = [
  "autoTitle",
  "rememberParamsPerModel",
  "reasoningEffort",
  "preserveThinking",
  "collapseHtmlArtifacts",
  "allowArtifactNetworkAccess",
  "searchImages",
  "autoHealToolCalls",
  "nudgeToolCalls",
  "deduplicateToolCalls",
  "autoCompactEnabled",
  "autoCompactPercent",
  "autoCompactPercentByModel",
  "keepRunningWhenTabClosed",
  "maxToolCallsPerMessage",
  "toolCallTimeout",
  "reasoningEnabled",
  "toolsEnabled",
  "codeToolsEnabled",
  "webFetchToolsEnabled",
  "deepResearchEnabled",
  "researchWebsitePolicy",
  "researchMcpSources",
  "researchModelTimeoutSeconds",
  "mcpEnabledForChat",
  "mcpChatServerIds",
  "confirmToolCalls",
  "permissionMode",
  "sandboxLevel",
  "ragSource",
  "ragMode",
  "ragTopK",
  "ragAutoInject",
  "ragAutoInjectMinScore",
  "ragOcrScanned",
  "ragCaptionFigures",
  "expandQuantizations",
  "showAllQuantizations",
  "fitOnDeviceOnly",
  "speculativeType",
  "gpuMemoryMode",
] as const satisfies readonly ScalarSettingKey[];

const locallyRememberedModels = new Set<string>();
const modelsShowingPresetPick = new Set<string>();
// Pre-hydration edits are patches: whole rows would drop the server's other keys.
const modelsWithForgottenSampling = new Set<string>();
const modelSamplingForgetsBeforeHydration = new Map<string, Set<string>>();
const samplingForgetsInFlight = new Map<string, Set<string>>();
const modelParamEditsBeforeHydration = new Map<string, PersistedInferenceParams>();
/** Lazy to avoid an import-cycle TDZ; memoized so += 1 bumps accumulate. */
let inferenceParamMutationVersionsCache: Record<
  PersistedInferenceParamKey,
  number
> | null = null;

function inferenceParamMutationVersions(): Record<
  PersistedInferenceParamKey,
  number
> {
  inferenceParamMutationVersionsCache ??= Object.fromEntries(
    PERSISTED_INFERENCE_PARAM_KEYS.map((key) => [key, 0]),
  ) as Record<PersistedInferenceParamKey, number>;
  return inferenceParamMutationVersionsCache;
}
const scalarSettingMutationVersions = Object.fromEntries(
  SCALAR_SETTING_KEYS.map((key) => [key, 0]),
) as Record<ScalarSettingKey, number>;

export function reasoningDefaultVersion(): string {
  const { reasoningEnabled, reasoningEffort } = scalarSettingMutationVersions;
  return `${reasoningEnabled}:${reasoningEffort}`;
}

let loadedModelReasoningMode: {
  checkpoint: string;
  enabled: boolean;
  reasoningMutationVersion: number;
  fromLoad: boolean;
} | null = null;

export function noteLoadedModelReasoningMode(
  checkpoint: string,
  enabled: boolean,
  fromLoad = false,
): void {
  const state = useChatRuntimeStore.getState();
  const previous = loadedModelReasoningMode;
  loadedModelReasoningMode = {
    checkpoint,
    enabled:
      threadScopedOverride("reasoningEnabled") !== undefined
        ? installationReasoningEnabled(state)
        : enabled,
    reasoningMutationVersion:
      scalarSettingMutationVersions.reasoningEnabled,
    // Sticky: refresh() calls this again with false right after load marks it.
    fromLoad:
      fromLoad ||
      (previous !== null &&
        sameCheckpointIdentity(previous.checkpoint, checkpoint) &&
        previous.reasoningMutationVersion ===
          scalarSettingMutationVersions.reasoningEnabled &&
        previous.fromLoad),
  };
}

function hasKeys(value: object): boolean {
  return Object.keys(value).length > 0;
}

function getSettingsHydrationVersions(): SettingsHydrationVersions {
  return {
    inferenceParams: { ...inferenceParamMutationVersions() },
    scalarSettings: { ...scalarSettingMutationVersions },
    presets: {
      customPresets: customPresetsMutationVersion,
      activePreset: activePresetMutationVersion,
      activePresetSource: activePresetSourceMutationVersion,
    },
  };
}

function cacheHydratedSettings(
  settings: PersistedChatSettings,
  versions: SettingsHydrationVersions,
): void {
  for (const [name, setting] of Object.entries(MIRRORED_SETTINGS)) {
    const field = name as MirroredSettingKey;
    const value = settings[field];
    if (value === undefined) continue;
    if (
      scalarSettingMutationVersions[field] !== versions.scalarSettings[field]
    ) {
      continue;
    }
    writeStorageValue(setting.storageKey, setting.encode(value));
  }
}

function readStoredSettingValue(
  setting: { storageKey: string } & MirroredSettingCodec,
): unknown {
  const raw = readStorageValue(setting.storageKey);
  return raw === null ? undefined : setting.decode(raw);
}

function backfillMirroredSettings(settings: PersistedChatSettings): void {
  const patch: SettingsPatch = {};
  for (const [name, setting] of Object.entries(MIRRORED_SETTINGS)) {
    const field = name as MirroredSettingKey;
    if (settings[field] !== undefined) continue;
    const value = setting.readForBackfill
      ? setting.readForBackfill()
      : readStoredSettingValue(setting);
    if (value === undefined) continue;
    (patch as Record<string, unknown>)[field] = value;
  }
  if (hasKeys(patch)) saveSettingsPatch(patch);
}

function getChangedInferenceParams(
  nextParams: InferenceParams,
  currentParams: InferenceParams,
  bumpVersions = true,
  minPChoiceEdited = false,
): PersistedInferenceParams {
  const changedParams: PersistedInferenceParams = {};
  const minPChoiceChanged =
    bumpVersions &&
    (minPChoiceEdited ||
      !Object.is(nextParams.minP, currentParams.minP) ||
      !Object.is(nextParams.minPMode, currentParams.minPMode));
  for (const key of PERSISTED_INFERENCE_PARAM_KEYS) {
    const nextValue = nextParams[key];
    if (
      Object.is(nextValue, currentParams[key]) &&
      !(minPChoiceChanged && (key === "minP" || key === "minPMode"))
    ) {
      continue;
    }
    if (bumpVersions) {
      inferenceParamMutationVersions()[key] += 1;
    }
    if (nextValue !== undefined) {
      setInferenceParam(changedParams as InferenceParams, key, nextValue);
    }
  }
  // A written number carries its mode, or the next read treats it as legacy.
  if (changedParams.minP !== undefined && nextParams.minPMode !== undefined) {
    changedParams.minPMode = nextParams.minPMode;
  }
  return changedParams;
}

function persistReplayedParams(
  state: ChatRuntimeStore,
  nextParams: InferenceParams,
  replayed: boolean,
): void {
  if (!replayed) {
    return;
  }
  const changed = getChangedInferenceParams(
    hasReceivedLimit(state, nextParams.checkpoint)
      ? { ...nextParams, maxTokens: state.params.maxTokens }
      : nextParams,
    state.params,
  );
  if (state.settingsHydrated && hasKeys(changed)) {
    saveSettingsPatch({ inferenceParams: changed });
    noteThreadScopedDefaults(changed);
  }
}

function trackParamsByModel(
  state: ChatRuntimeStore,
  paramsByModel: Record<string, PersistedInferenceParams> | null,
  modelId: string | undefined,
): Record<string, PersistedInferenceParams> | null {
  if (!state.settingsHydrated) {
    return null;
  }
  if (paramsByModel && modelId) {
    locallyRememberedModels.add(modelId);
  }
  return paramsByModel;
}

function getReplayStatePatch(
  state: ChatRuntimeStore,
  nextParams: InferenceParams,
  outgoing: Record<string, PersistedInferenceParams> | null,
  baseParams: InferenceParams,
): Partial<ChatRuntimeStore> {
  persistReplayedParams(state, nextParams, baseParams !== state.params);
  return outgoing ? { paramsByModel: outgoing } : {};
}

function getParamsByModelAfterEdit(
  state: ChatRuntimeStore,
  outgoing: Record<string, PersistedInferenceParams> | null,
  nextParams: InferenceParams,
  changedParams: PersistedInferenceParams,
  persist: boolean,
): Record<string, PersistedInferenceParams> | null {
  if (!persist) {
    return outgoing;
  }
  keepEditedSamplingFromForget(state, nextParams.checkpoint, changedParams);
  // After a preset pick file only edits: a snapshot would replay preset values later.
  if (
    (nextParams.checkpoint !== state.params.checkpoint && nextParams.checkpoint === modelForEdits(state)) ||
    modelsShowingPresetPick.has(nextParams.checkpoint) ||
    modelsWithForgottenSampling.has(nextParams.checkpoint)
  ) {
    const base = outgoing ?? state.paramsByModel;
    const delta = recordMaxTokensAsMax(
      pickRememberedChanges(changedParams),
      rememberedWindow(nextParams.checkpoint),
    );
    const partial = state.rememberParamsPerModel && hasKeys(delta)
      ? { ...base, [nextParams.checkpoint]: { ...base[nextParams.checkpoint], ...delta } }
      : null;
    return trackParamsByModel(state, partial, nextParams.checkpoint) ?? outgoing;
  }
  const recorded = trackParamsByModel(
    state,
    getRememberedParamsPatch(
      state.rememberParamsPerModel,
      outgoing ?? state.paramsByModel,
      nextParams.checkpoint,
      changedParams,
      recordMaxTokensAsMax(
        pickRememberedParams(withoutActiveThreadParams(state, nextParams)),
        rememberedWindow(nextParams.checkpoint),
        changedParams.maxTokens === undefined
          ? (outgoing ?? state.paramsByModel)[nextParams.checkpoint]?.maxTokens
          : undefined,
      ),
    ),
    nextParams.checkpoint,
  );
  return recorded ?? outgoing;
}

function loadedMinP(state: ChatRuntimeStore): number {
  const thinking = state.supportsReasoning
    ? resolveQwenThinkingParams(
        state.params.checkpoint,
        state.reasoningAlwaysOn || state.reasoningEnabled,
        state.activeGgufVariant,
      )
    : null;
  return thinking?.minP ?? state.loadedSampling?.minP ?? DEFAULT_INFERENCE_PARAMS.minP;
}

function forgetBeforeHydration(modelId: string, keys: Iterable<string>): void {
  const pending = modelSamplingForgetsBeforeHydration.get(modelId) ?? new Set<string>();
  const edits = modelParamEditsBeforeHydration.get(modelId);
  for (const key of keys) {
    pending.add(key);
    if (edits) delete edits[key as keyof PersistedInferenceParams];
  }
  modelSamplingForgetsBeforeHydration.set(modelId, pending);
}

function keepEditedSamplingFromForget(
  state: ChatRuntimeStore,
  modelId: string,
  edited: PersistedInferenceParams,
): void {
  const pending = [
    samplingForgetsInFlight.get(modelId),
    state.settingsHydrated
      ? undefined
      : modelSamplingForgetsBeforeHydration.get(modelId),
  ];
  for (const key of Object.keys(edited)) {
    for (const keys of pending) keys?.delete(key);
  }
}

function forgetModelParams(
  state: ChatRuntimeStore,
  outgoing: Record<string, PersistedInferenceParams> | null,
  modelId: string,
): Record<string, PersistedInferenceParams> | null {
  if (!(state.rememberParamsPerModel && modelId && state.settingsHydrated)) {
    return outgoing;
  }
  const current = outgoing ?? state.paramsByModel;
  const chatOwnsSampling = threadCapturesSampling();
  const forgotten: string[] = presetPickForgetsKeys(state.params);
  if (!chatOwnsSampling) {
    modelsShowingPresetPick.add(modelId);
  }
  saveSettingsPatch({ forgetInferenceParamsByModel: { [modelId]: forgotten } });
  if (current[modelId] === undefined) return outgoing;
  return withoutRememberedModelKeys(current, modelId, new Set(forgotten));
}

function withoutRememberedModelKeys(
  current: Record<string, PersistedInferenceParams>,
  modelId: string,
  keys: ReadonlySet<string>,
): Record<string, PersistedInferenceParams> {
  const entry = current[modelId];
  if (entry === undefined) return current;
  const kept = Object.fromEntries(
    Object.entries(entry).filter(([key]) => !keys.has(key)),
  ) as PersistedInferenceParams;
  const next = { ...current };
  if (hasKeys(kept)) next[modelId] = kept;
  else delete next[modelId];
  return next;
}

function presetPickForgetsKeys(params: InferenceParams): (keyof PresetOwnedParams)[] {
  const chatOwnsSampling = threadCapturesSampling();
  const keys = Object.keys(getPresetOwnedParams(params)) as (keyof PresetOwnedParams)[];
  return keys.filter((key) => !(chatOwnsSampling && isThreadScopedParamKey(key)));
}

function persistPresetDefaults(params: InferenceParams): PersistedInferenceParams {
  const chatOwnsSampling = threadCapturesSampling();
  const owned = getPresetOwnedParams(params) as Record<string, unknown>;
  const defaults = Object.fromEntries(
    Object.entries(owned).filter(
      ([key]) => !(chatOwnsSampling && isThreadScopedParamKey(key)),
    ),
  ) as PersistedInferenceParams;
  if (hasKeys(defaults)) {
    saveSettingsPatch({ inferenceParams: defaults });
  }
  return defaults;
}

function heldPresetEditedKeys(
  activePreset: string,
  source: ChatPresetSource,
  editedKeys: readonly RecommendedSamplingKey[],
): RecommendedSamplingKey[] {
  if (source !== "modified") return [];
  if (getPresetSource(activePreset) === "custom") {
    return [...RECOMMENDED_SAMPLING_KEYS];
  }
  return [...new Set(editedKeys)];
}

function keptKeysMap(
  keys: readonly RecommendedSamplingKey[],
  kept: boolean,
): Partial<Record<RecommendedSamplingKey, boolean>> {
  return Object.fromEntries(keys.map((key) => [key, kept]));
}

function presetEditedKeysPatch(
  source: ChatPresetSource,
  editedKey: RecommendedSamplingKey | undefined,
): Partial<Record<RecommendedSamplingKey, boolean>> {
  if (source !== "modified") return keptKeysMap(RECOMMENDED_SAMPLING_KEYS, false);
  return keptKeysMap(editedKey ? [editedKey] : [], true);
}

function notePresetOnLoad(
  state: ChatRuntimeStore,
  modelId: string,
  switched: boolean,
  fromModelDefaults = false,
): void {
  if (!modelId || !(switched || fromModelDefaults)) return;
  if (state.activePresetSource === "custom" ||
      (state.activePresetSource === "modified" && state.receivedPreset)) {
    modelsShowingPresetPick.add(modelId);
  } else if (switched || state.activePresetSource === "builtin-default") {
    // A same-model poll under edited values replaces nothing, so keeps the mark.
    modelsShowingPresetPick.delete(modelId);
  }
}

let presetForgottenKeys: readonly (keyof PresetOwnedParams)[] = [];

/** What a custom preset's pick forgot and `remembered` lacks comes from the preset, not the model being
 *  left. Callers skip it for loads that keep the visible settings (`trackQueuedSettings: false`). */
function withSelectedPreset(
  state: ChatRuntimeStore,
  params: InferenceParams,
  remembered: PersistedInferenceParams | undefined,
): InferenceParams {
  if (!state.rememberParamsPerModel) return params;
  if (state.activePresetSource === "modified" && state.receivedPreset) {
    return { ...params, ...state.receivedPreset };
  }
  if (state.activePresetSource !== "custom") return params;
  const preset = state.customPresets.find((p) => p.name === state.activePreset);
  if (!preset) return params;
  const owned = getPresetOwnedParams(preset.params);
  const filled = presetForgottenKeys.filter(
    (key) => remembered?.[key] === undefined && params[key] !== owned[key],
  );
  if (filled.length === 0) return params;
  return { ...params, ...Object.fromEntries(filled.map((key) => [key, owned[key]])) };
}

/** What the loaded model had before settings were changed for the one being loaded. */
let loadEdits: {
  before: PersistedInferenceParams;
  presetPicked: boolean;
  policy: Pick<ChatRuntimeStore, "activePresetSource" | "presetEditedKeys">;
} | null = null;

export let samplingEditVersion = 0;

/** Tokens the open chat (the longest of `threadIds`) holds, undefined for an empty one. A count made for another model is close enough here. */
export function openChatTokens(
  state: Pick<ChatRuntimeStore, "activeThreadId" | "contextUsageByThreadId">,
  threadIds: (string | null | undefined)[] = [state.activeThreadId],
): number | undefined {
  const tokens = threadIds.map((id) => {
    const usage = id ? state.contextUsageByThreadId[id] : undefined;
    return usage?.recountedTokens ?? usage?.contextTokens ?? usage?.totalTokens ?? 0;
  });
  return Math.ceil(Math.max(0, ...tokens)) || undefined;
}

export function modelOnPage(state: Pick<ChatRuntimeStore, "loadingModelPick" | "params">): string {
  const pick = state.loadingModelPick;
  return pick && !pick.selectionSuperseded
    ? withoutNamedQuant(pick.id, pick.ggufVariant)
    : state.params.checkpoint;
}

function modelForEdits(state: ChatRuntimeStore): string {
  return state.rememberParamsPerModel ? modelOnPage(state) : state.params.checkpoint;
}

function shownParams(state: ChatRuntimeStore, keys: string[]): PersistedInferenceParams {
  return Object.fromEntries(keys.map((key) => [key, state.params[key as PersistedInferenceParamKey]]));
}

function noteLoadEdits(state: ChatRuntimeStore, edited: PersistedInferenceParams, presetPicked: boolean): void {
  if (!loadEdits) return;
  loadEdits.before = { ...shownParams(state, Object.keys(pickRememberedChanges(edited))), ...loadEdits.before };
  loadEdits.presetPicked ||= presetPicked;
}

function undoLoadEdits(state: ChatRuntimeStore): Partial<ChatRuntimeStore> {
  const edits = loadEdits;
  let undone: Partial<ChatRuntimeStore> = {};
  if (edits && state.params.checkpoint && hasKeys(edits.before)) {
    const { before, presetPicked, policy } = edits;
    if (presetPicked) {
      undone = { paramsByModel: forgetModelParams(state, null, state.params.checkpoint) ?? state.paramsByModel };
    } else {
      saveSettingsPatch({
        inferenceParams: before,
        activePresetSource: policy.activePresetSource,
        presetEditedKeys: {
          ...keptKeysMap(RECOMMENDED_SAMPLING_KEYS, false),
          ...keptKeysMap(policy.presetEditedKeys, true),
        },
      });
      if (sentFromDraft && sentFromDraft.threadId === pendingPairingThreadId) {
        sentFromDraft.typed = typedForNewChat(state);
      }
      noteThreadScopedDefaults(before);
      undone = { ...policy, params: restoreThreadScopedParams({ ...state.params, ...before }) };
    }
  }
  loadEdits = null;
  return undone;
}

function rememberOutgoingModel(
  state: ChatRuntimeStore,
  outgoing: InferenceParams,
): Record<string, PersistedInferenceParams> | null {
  if (!state.settingsHydrated && outgoing.checkpoint) {
    modelLeftBeforeHydration = outgoing.checkpoint;
  }
  // Preset values are not this model's own: filed, they outrank its recommendation (#14068).
  if (
    state.activePresetSource === "custom" ||
    modelsShowingPresetPick.has(outgoing.checkpoint)
  ) {
    loadEdits = null;
    return null;
  }
  const picked = pickRememberedParams(
    withoutActiveThreadParams(state, outgoing),
  );
  loadEdits = null;
  const forgotten = modelsWithForgottenSampling.has(outgoing.checkpoint);
  if (forgotten) for (const key of SAVED_SAMPLING_KEYS) delete picked[key];
  const snapshot = recordMaxTokensAsMax(
    picked,
    rememberedWindow(outgoing.checkpoint),
    state.paramsByModel[outgoing.checkpoint]?.maxTokens,
  );
  // Seed only: a later full snapshot would overwrite another tab's keys.
  const seeding = state.paramsByModel[outgoing.checkpoint] === undefined;
  const next = trackParamsByModel(
    state,
    getRememberedParamsPatch(
      state.rememberParamsPerModel,
      state.paramsByModel,
      outgoing.checkpoint,
      snapshot,
      forgotten
        ? { ...state.paramsByModel[outgoing.checkpoint], ...snapshot }
        : snapshot,
    ),
    outgoing.checkpoint,
  );
  if (next && state.settingsHydrated && outgoing.checkpoint && seeding) {
    saveSettingsPatch({
      inferenceParamsByModel: { [outgoing.checkpoint]: snapshot },
    });
  }
  return next;
}

function persistParamEdit(
  changedParams: PersistedInferenceParams,
  state: ChatRuntimeStore,
  paramsByModel: Record<string, PersistedInferenceParams> | null,
  modelId: string | undefined,
  derived: boolean,
  preset?: { values: InferenceParams; pinsSampling: boolean },
): void {
  if (!hasKeys(changedParams) && !preset) return;
  // Changed keys only: the server merges per key; others would overwrite another tab's.
  const rememberedChanges = recordMaxTokensAsMax(
    pickRememberedChanges(changedParams),
    modelId ? rememberedWindow(modelId) : null,
  );
  if (hasKeys(changedParams)) {
    const patch: SettingsPatch = {
      inferenceParams: changedParams,
      ...((paramsByModel || !state.settingsHydrated) && modelId && hasKeys(rememberedChanges)
        ? { inferenceParamsByModel: { [modelId]: rememberedChanges } }
        : {}),
    };
    if (state.settingsHydrated) saveSettingsPatch(patch);
    else {
      preHydrationPatch ??= {};
      mergePatch(preHydrationPatch, patch);
    }
  }
  const defaults = preset ? persistPresetDefaults(preset.values) : undefined;
  // Derived values can be tab-specific, so they are not broadcast.
  if (derived && !defaults) return;
  const shared = defaults ?? changedParams;
  const sharedKeys = RECOMMENDED_SAMPLING_KEYS.filter(
    (key) => key in shared || (key === "minP" && "minPMode" in shared),
  );
  const releaseAll = preset
    ? !preset.pinsSampling
    : state.activePresetSource === "builtin-default" && sharedKeys.length > 0;
  const samplingHolds = releaseAll
    ? keptKeysMap(RECOMMENDED_SAMPLING_KEYS, false)
    : Object.fromEntries(sharedKeys.map((key) => [
        key,
        preset?.pinsSampling === true || state.activePresetSource === "custom" ||
          state.presetEditedKeys.includes(key),
      ]));
  const limit = modelId && changedParams.maxTokens !== undefined &&
      externalAtMax(modelId, changedParams.maxTokens)
    ? REMEMBERED_MAX_TOKENS_MAX
    : rememberedChanges.maxTokens;
  broadcastParamEdit(
    modelId,
    { ...changedParams, ...defaults },
    samplingHolds,
    defaults ? defaults.maxTokens : limit,
    defaults,
  );
}

function broadcastParamEdit(
  checkpoint: string | undefined,
  values: PersistedInferenceParams,
  samplingHolds: Partial<Record<RecommendedSamplingKey, boolean>>,
  rememberedMaxTokens?: number,
  defaults?: PersistedInferenceParams,
): void {
  // Never publish load-only maxSeqLength: it can be staged before the checkpoint switches.
  const shared = { ...values };
  delete shared.maxSeqLength;
  if (!hasKeys(shared) && !hasKeys(samplingHolds)) return;
  const order = nextEditOrder([
    ...Object.keys(shared).flatMap((key) => [key, `model:${checkpoint}:${key}`]),
    ...Object.keys(samplingHolds).flatMap((key) => [`hold:${key}`, `hold:${checkpoint}:${key}`]),
    ...(hasKeys(samplingHolds) ? ["activePresetSource"] : []),
    ...(defaults ? ["activePreset"] : []),
  ]);
  if (useChatRuntimeStore.getState().rememberParamsPerModel) notePickedForModel(checkpoint, shared, order);
  writeStorageValue(
    CROSS_WINDOW_EDIT_KEY,
    JSON.stringify({
      key: CROSS_WINDOW_PARAMS_EDIT,
      raw: JSON.stringify(shared),
      forgetKeys: defaults && Object.keys(defaults),
      samplingHolds,
      rememberedMaxTokens,
      checkpoint,
      ...order,
    }),
  );
}

function getHydratedCustomPresets(
  settings: PersistedChatSettings,
  state: ChatRuntimeStore,
): Preset[] {
  settings = normalizeSavedChatSettings(settings);
  return (
    settings.customPresets?.map((preset) => {
      const loadConfig = normalizePresetLoadConfig(preset.loadConfig);
      return {
        name: preset.name,
        params: {
          ...DEFAULT_INFERENCE_PARAMS,
          ...preset.params,
        },
        ...(loadConfig ? { loadConfig } : {}),
      };
    }) ?? state.customPresets
  );
}

function getHydratedPresetState(
  settings: PersistedChatSettings,
  state: ChatRuntimeStore,
  versions: PresetHydrationVersions,
): Partial<
  Pick<
    ChatRuntimeStore,
    "customPresets" | "activePreset" | "activePresetSource" | "presetEditedKeys"
  >
> {
  const nextState: Partial<
    Pick<
      ChatRuntimeStore,
      "customPresets" | "activePreset" | "activePresetSource" | "presetEditedKeys"
    >
  > = {};
  if (customPresetsMutationVersion === versions.customPresets) {
    nextState.customPresets = getHydratedCustomPresets(settings, state);
  }
  if (activePresetMutationVersion === versions.activePreset) {
    nextState.activePreset = settings.activePreset ?? state.activePreset;
  }
  const activePreset = nextState.activePreset ?? state.activePreset;
  const savedSource = settings.activePresetSource ?? getPresetSource(activePreset);
  const sourceEditedLocally =
    activePresetSourceMutationVersion !== versions.activePresetSource;
  if (!sourceEditedLocally) nextState.activePresetSource = savedSource;
  const savedKeys = heldPresetEditedKeys(
    activePreset,
    savedSource,
    RECOMMENDED_SAMPLING_KEYS.filter((key) => settings.presetEditedKeys?.[key]),
  );
  nextState.presetEditedKeys = sourceEditedLocally
    ? heldPresetEditedKeys(activePreset, state.activePresetSource, [
        ...savedKeys.filter((key) => !releasedBeforeHydration.has(key)),
        ...state.presetEditedKeys,
      ])
    : savedKeys;
  releasedBeforeHydration.clear();
  notePresetOnLoad(
    { ...state, ...nextState } as ChatRuntimeStore,
    state.params.checkpoint,
    nextState.activePresetSource !== undefined,
  );
  return nextState;
}

const receivedParamVersions = new Map<
  PersistedInferenceParamKey,
  { version: number; checkpoint: string }
>();
const releasedBeforeHydration = new Set<RecommendedSamplingKey>();

function pickLocallyEditedParams(
  params: InferenceParams,
  versions: SettingsHydrationVersions,
): PersistedInferenceParams {
  const edited: PersistedInferenceParams = {};
  for (const key of REMEMBERED_INFERENCE_PARAM_KEYS) {
    const version = inferenceParamMutationVersions()[key];
    if (version !== versions.inferenceParams[key] && version !== receivedParamVersions.get(key)?.version) {
      setInferenceParam(edited as InferenceParams, key, params[key]);
    }
  }
  return edited;
}

let loadedContext: { checkpoint: string; cap: number } | null = null;
let receivedTokenLimit: { checkpoint: string; value: number } | null = null;

function hasReceivedLimit(state: ChatRuntimeStore, checkpoint: string): boolean {
  return receivedTokenLimit?.checkpoint === checkpoint || state.receivedPreset?.maxTokens !== undefined;
}

function liveReceivedLimit(state: ChatRuntimeStore, cap: number | undefined): number | undefined {
  const checkpoint = state.params.checkpoint;
  if (cap === undefined || !hasReceivedLimit(state, checkpoint)) return undefined;
  // A later model-specific edit outranks the preset's literal limit.
  const received = receivedTokenLimit?.checkpoint === checkpoint ? receivedTokenLimit.value : undefined;
  const limit = state.rememberParamsPerModel
    ? state.paramsByModel[checkpoint]?.maxTokens ?? state.receivedPreset?.maxTokens ?? received
    : received;
  return limit === undefined ? undefined : Math.min(limit, cap);
}

function noteLoadedContext(checkpoint: string, cap: number | undefined): void {
  if (cap !== undefined) {
    loadedContext = { checkpoint, cap };
  }
}

function loadedContextFor(checkpoint: string): number | null {
  return loadedContext?.checkpoint === checkpoint ? loadedContext.cap : null;
}

/** The window a memory entry's "Max" is measured against. Keyed by checkpoint, never
 *  loadedContextLength: a switch records the outgoing model after the incoming one may have
 *  published its own. An external model's cap is the provider's, not a window. */
function rememberedWindow(checkpoint: string): number | null {
  return isExternalModelId(checkpoint) ? null : loadedContextFor(checkpoint);
}

export function capParamsToLoadedContext(
  state: ChatRuntimeStore,
  params: InferenceParams,
): InferenceParams {
  const residentContextCap = isExternalModelId(params.checkpoint)
    ? null
    : state.loadedContextLength;
  const cap = loadedContextFor(params.checkpoint) ?? residentContextCap ?? externalDisplayCap(params.checkpoint);
  if (params.maxTokens === REMEMBERED_MAX_TOKENS_MAX) {
    return { ...params, maxTokens: cap ?? state.params.maxTokens };
  }
  return cap !== null && params.maxTokens > cap
    ? { ...params, maxTokens: cap }
    : params;
}

let modelLoadedBeforeHydration: string | null = null;

let modelLeftBeforeHydration: string | null = null;

function noteModelDefaultsBeforeHydration(
  checkpoint: string,
  ownsPersistedGlobal: boolean,
): void {
  if (!ownsPersistedGlobal) {
    modelLoadedBeforeHydration = checkpoint;
    return;
  }
  if (!sameCheckpointIdentity(modelLoadedBeforeHydration, checkpoint)) {
    modelLoadedBeforeHydration = null;
  }
  if (sameCheckpointIdentity(unownedCheckpointBeforeHydration, checkpoint)) {
    unownedCheckpointBeforeHydration = null;
  }
}

function externalCheckpointRefusesDeepResearch(
  checkpoint: string | null | undefined,
): boolean {
  const parsed = parseExternalModelId(checkpoint);
  if (!parsed) return false;
  const provider = useExternalProvidersStore
    .getState()
    .providers.find((candidate) => candidate.id === parsed.providerId);
  return (
    providerModelSupportsStudioTools(provider?.providerType, parsed.modelId) !==
    true
  );
}

function localCheckpointRefusesDeepResearch(state: ChatRuntimeStore): boolean {
  return Boolean(
    state.params.checkpoint &&
      !state.modelLoading &&
      !isExternalModelId(state.params.checkpoint) &&
      !state.supportsTools,
  );
}

/** Kimi rejects search with thinking on, so restores must keep pills exclusive. */
function isKimiCheckpoint(checkpoint: string | null | undefined): boolean {
  const parsed = parseExternalModelId(checkpoint);
  if (!parsed) return false;
  return kimiSearchExcludesThinking(
    useExternalProvidersStore
      .getState()
      .providers.find((candidate) => candidate.id === parsed.providerId)
      ?.providerType,
    parsed.modelId,
  );
}

function getHydratedSettingsState(
  settings: PersistedChatSettings,
  state: ChatRuntimeStore,
  versions: SettingsHydrationVersions,
  presetState: Partial<ChatRuntimeStore>,
): Partial<ChatRuntimeStore> {
  settings = normalizeSavedChatSettings(settings);
  const nextState: Partial<ChatRuntimeStore> = {};
  const checkpoint = state.params.checkpoint;
  const loadedBeforeHydration = sameCheckpointIdentity(
    modelLoadedBeforeHydration,
    checkpoint,
  );
  modelLoadedBeforeHydration = null;
  const remembersPerModel =
    settings.rememberParamsPerModel !== undefined &&
    scalarSettingMutationVersions.rememberParamsPerModel ===
      versions.scalarSettings.rememberParamsPerModel
      ? settings.rememberParamsPerModel
      : state.rememberParamsPerModel;
  // A model loaded mid-flight has no entry, so the global set would overwrite its defaults.
  const keepModelDefaults =
    remembersPerModel &&
    loadedBeforeHydration &&
    settings.inferenceParamsByModel?.[checkpoint] === undefined;
  const params = { ...state.params };
  for (const key of PERSISTED_INFERENCE_PARAM_KEYS) {
    const value = settings.inferenceParams?.[key];
    if (value !== undefined && isHeldThreadScopedField(key)) {
      if ((receivedParamVersions.get(key)?.version ?? 0) <= versions.inferenceParams[key]) {
        hydratedDefaultsByHeldField.set(key, value);
      }
      continue;
    }
    if (
      value !== undefined &&
      !keepModelDefaults &&
      !(loadedBeforeHydration && key === "maxSeqLength") &&
      inferenceParamMutationVersions()[key] === versions.inferenceParams[key]
    ) {
      setInferenceParam(params, key, value);
    }
  }
  nextState.params = params;
  if (settings.inferenceParamsByModel !== undefined) {
    const hydrated: Record<string, PersistedInferenceParams> = {};
    for (const [modelId, entry] of Object.entries(
      settings.inferenceParamsByModel,
    )) {
      hydrated[modelId] = entry;
    }
    for (const modelId of locallyRememberedModels) {
      const local = state.paramsByModel[modelId];
      if (local) {
        hydrated[modelId] = local;
      }
    }
    for (const [modelId, patch] of modelParamEditsBeforeHydration) {
      hydrated[modelId] = { ...hydrated[modelId], ...patch };
      locallyRememberedModels.add(modelId);
    }
    modelParamEditsBeforeHydration.clear();
    if (checkpoint) {
      const edited = recordMaxTokensAsMax(
        pickLocallyEditedParams(params, versions),
        rememberedWindow(checkpoint),
      );
      if (hasKeys(edited)) {
        hydrated[checkpoint] = { ...hydrated[checkpoint], ...edited };
      }
    }
    nextState.paramsByModel = hydrated;
  } else if (checkpoint) {
    const edited = recordMaxTokensAsMax(
      pickLocallyEditedParams(params, versions),
      rememberedWindow(checkpoint),
    );
    if (hasKeys(edited)) {
      nextState.paramsByModel = {
        ...state.paramsByModel,
        [checkpoint]: { ...state.paramsByModel[checkpoint], ...edited },
      };
    }
  }
  const left = modelLeftBeforeHydration;
  modelLeftBeforeHydration = null;
  const byModel = nextState.paramsByModel ?? state.paramsByModel;
  if (
    remembersPerModel &&
    left &&
    !sameCheckpointIdentity(left, checkpoint) &&
    !byModel[left]
  ) {
    const inherited: PersistedInferenceParams = {};
    for (const key of REMEMBERED_INFERENCE_PARAM_KEYS) {
      const value = settings.inferenceParams?.[key];
      if (value !== undefined) {
        setInferenceParam(inherited as InferenceParams, key, value);
      }
    }
    if (hasKeys(inherited)) {
      nextState.paramsByModel = {
        ...byModel,
        [left]: recordMaxTokensAsMax(inherited, rememberedWindow(left)),
      };
    }
  }
  for (const [modelId, keys] of modelSamplingForgetsBeforeHydration) {
    nextState.paramsByModel = withoutRememberedModelKeys(
      nextState.paramsByModel ?? state.paramsByModel,
      modelId,
      keys,
    );
  }
  modelSamplingForgetsBeforeHydration.clear();

  if (
    settings.preserveThinking !== undefined &&
    scalarSettingMutationVersions.preserveThinking ===
      versions.scalarSettings.preserveThinking
  ) {
    notePreserveThinkingPreference(settings.preserveThinking);
  }
  for (const key of SCALAR_SETTING_KEYS) {
    const value = settings[key];
    // The mirror never holds "full"; don't let its level override an accepted bypass.
    if (
      state.permissionMode === "full" &&
      (key === "permissionMode" || key === "confirmToolCalls")
    ) {
      continue;
    }
    if (loadShadowOwnsMirroredSetting(key, state)) {
      continue;
    }
    // A stored false would ask a model that cannot stop thinking to stop.
    if (
      key === "reasoningEnabled" &&
      value === false &&
      state.reasoningAlwaysOn
    ) {
      continue;
    }
    if (
      key === "reasoningEnabled" &&
      loadEstablishedReasoningMode(state, true)
    ) {
      continue;
    }
    // A held pre-hydration click bumps no version, so the server value would win.
    if (isHeldThreadScopedField(key)) {
      if (
        value !== undefined &&
        scalarSettingMutationVersions[key] === versions.scalarSettings[key]
      ) {
        if (key === "reasoningEffort") globalReasoningEffortSaved = true;
        hydratedDefaultsByHeldField.set(key, value);
      }
      continue;
    }
    if (appSelectionOwnsPill(state, key) || temporaryChatHoldsPill(state, key)) continue;
    if (key === "mcpChatServerIds") {
      if (
        value !== undefined &&
        scalarSettingMutationVersions[key] === versions.scalarSettings[key] &&
        threadScopedSettingsThreadId === null &&
        !hasPickedApps(state)
      ) {
        nextState.mcpChatServerIds = defaultChatApps(value as string[]);
      }
      continue;
    }
    if (
      value !== undefined &&
      scalarSettingMutationVersions[key] === versions.scalarSettings[key]
    ) {
      if (
        key === "deepResearchEnabled" &&
        (state.permissionMode === "full" ||
          isPillClampedOff(state, "deepResearchEnabled") ||
          createImageHoldsResearch())
      ) {
        nextState.deepResearchEnabled = false;
        continue;
      }
      if (key === "reasoningEffort") globalReasoningEffortSaved = true;
      (nextState as Record<ScalarSettingKey, unknown>)[key] = value;
    }
  }
  const remembered = rowsForQuant(
    { ...state, ...presetState, ...nextState },
    nextState.paramsByModel ?? state.paramsByModel,
    params.checkpoint,
  )[params.checkpoint];
  if (
    (nextState.rememberParamsPerModel ?? state.rememberParamsPerModel) &&
    remembered
  ) {
    // REMEMBERED, not PERSISTED: stored maxSeqLength must not replace the loaded context.
    const replayed = { ...params };
    for (const key of REMEMBERED_INFERENCE_PARAM_KEYS) {
      const value = remembered[key];
      const version = inferenceParamMutationVersions()[key];
      const received = receivedParamVersions.get(key);
      if (
        value !== undefined &&
        (version === versions.inferenceParams[key] ||
          (received?.version === version && received.checkpoint !== checkpoint))
      ) {
        setInferenceParam(replayed, key, value);
      }
    }
    if (replayed.maxTokens === REMEMBERED_MAX_TOKENS_MAX) {
      replayed.maxTokens =
        rememberedWindow(params.checkpoint) ??
        (isExternalModelId(params.checkpoint)
          ? null
          : state.loadedContextLength) ??
        params.maxTokens;
    }
    nextState.params = replayed;
  }
  const capped = nextState.params ?? params;
  // An external pick leaves the local model resident: its context isn't this cap.
  const residentContextCap = isExternalModelId(checkpoint)
    ? null
    : state.loadedContextLength;
  const cap = loadedContextFor(checkpoint) ?? residentContextCap;
  if (cap !== null && capped.maxTokens > cap) {
    nextState.params = { ...capped, maxTokens: cap };
  }
  return nextState;
}

function readCapBeforeMcp(): number | null {
  const saved = Number.parseInt(
    readStorageValue(MAX_TOOL_CALLS_BEFORE_MCP_KEY) ?? "",
    10,
  );
  return Number.isInteger(saved) && saved >= 0 ? saved : null;
}

let capBeforeMcp: number | null = readCapBeforeMcp();
// Received MCP changes await hydration; only the originating tab writes value and cap.
let receivedMcpTransition: boolean | undefined;

function saveCapBeforeMcp(value: number | null): void {
  capBeforeMcp = value;
  writeStorageValue(
    MAX_TOOL_CALLS_BEFORE_MCP_KEY,
    value === null ? "" : String(value),
  );
}

function saveCapPickedWithMcp(value: boolean): void {
  writeStorageValue(MAX_TOOL_CALLS_PICKED_WITH_MCP_KEY, value ? "true" : "");
}

function reconcileMcpToolCallCap(
  state: ChatRuntimeStore,
  previous: ChatRuntimeStore,
): void {
  if (state.mcpEnabledForChat !== receivedMcpTransition) receivedMcpTransition = undefined;
  // Before hydration the cap is the built-in default: don't save or restore it.
  if (!state.settingsHydrated) return;
  const received = receivedMcpTransition !== undefined;
  receivedMcpTransition = undefined;
  const current = state.maxToolCallsPerMessage;
  let next: number;
  if (state.mcpEnabledForChat) {
    const turnedOn =
      !previous.mcpEnabledForChat || !previous.settingsHydrated;
    if (
      !turnedOn ||
      current >= UNLIMITED_TOOL_CALLS ||
      readStorageValue(MAX_TOOL_CALLS_PICKED_WITH_MCP_KEY) === "true"
    ) {
      return;
    }
    if (received) capBeforeMcp = readCapBeforeMcp() ?? current;
    else saveCapBeforeMcp(current);
    next = UNLIMITED_TOOL_CALLS;
  } else {
    if (capBeforeMcp === null) return;
    next = capBeforeMcp;
    if (received) capBeforeMcp = null;
    else saveCapBeforeMcp(null);
    if (current < UNLIMITED_TOOL_CALLS) return;
  }
  if (!received && next !== current) {
    setScalarSettingVersion("maxToolCallsPerMessage", next, current);
    automaticMcpCaps.add(pendingPatch);
  }
  useChatRuntimeStore.setState({ maxToolCallsPerMessage: next });
}

function setScalarSettingVersion<K extends ScalarSettingKey>(
  key: K,
  value: ChatRuntimeStore[K],
  currentValue: ChatRuntimeStore[K],
): void {
  if (Object.is(value, currentValue)) {
    return;
  }
  const writeGlobal = () => {
    if (key === "reasoningEffort" && globalThreadScopedDefaults !== null) {
      globalThreadScopedDefaults = {
        ...globalThreadScopedDefaults,
        reasoningEffort: value as ReasoningEffort,
      };
    }
    if (key === "reasoningEffort") globalReasoningEffortSaved = true;
    scalarSettingMutationVersions[key] += 1;
    saveSettingsPatch({ [key]: value });
  };
  if (captureThreadScopedEdit(key, writeGlobal, value)) return;
  writeGlobal();
}

function localQwenMigrationSettings(
  state: ChatRuntimeStore,
): PersistedChatSettings {
  return {
    activePreset: state.activePreset,
    activePresetSource: state.activePresetSource,
    reasoningEnabled: installationReasoningEnabled(state),
    inferenceParams: pickRememberedParams(
      withoutActiveThreadParams(state, state.params),
    ),
    ...(Object.keys(state.paramsByModel).length > 0
      ? { inferenceParamsByModel: state.paramsByModel }
      : {}),
  };
}

let effortDisplacedByPin: ReasoningEffort | null = null;

/** First displacement wins, so pin-pin-clear restores the chat's own level. */
export function noteEffortDisplacedByPin(current: ReasoningEffort): void {
  if (!useChatRuntimeStore.getState().settingsHydrated) return;
  effortDisplacedByPin ??= current;
}

export function pinHoldsLiveEffort(): boolean {
  return (
    pinOwnsLiveReasoningEffort(useChatRuntimeStore.getState()) ||
    effortDisplacedByPin !== null
  );
}

export function takeEffortDisplacedByPin(): ReasoningEffort | null {
  const displaced = effortDisplacedByPin;
  effortDisplacedByPin = null;
  return (
    activeThreadScopedSettings?.reasoningEffort ??
    globalThreadScopedDefaults?.reasoningEffort ??
    displaced
  );
}

export function reconcilePinnedReasoningEffort(opts: {
  checkpoint: string;
  caps: ExternalReasoningCapabilities;
  providerType: string | null | undefined;
  apiType?: "chat_completions" | "responses";
}): void {
  const state = useChatRuntimeStore.getState();
  if (state.params.checkpoint !== opts.checkpoint) return;
  const pinned = externalReasoningTakesEffort(opts.caps)
    ? pinnedReasoningEffort(opts.checkpoint, opts.caps.reasoningEffortLevels)
    : null;
  if (!pinned && !pinHoldsLiveEffort()) return;
  const next = resolveExternalReasoningEffort({
    caps: opts.caps,
    providerType: opts.providerType,
    apiType: opts.apiType,
    current: pinned
      ? state.reasoningEffort
      : (takeEffortDisplacedByPin() ?? state.reasoningEffort),
    pinned,
    restore: pinned === null,
  });
  if (pinned) noteEffortDisplacedByPin(state.reasoningEffort);
  if (next === state.reasoningEffort) return;
  useChatRuntimeStore.setState((live) => ({
    reasoningEffort: next,
    queuedSettingsEpoch: live.queuedSettingsEpoch + 1,
  }));
}

function installationReasoningEnabled(state: ChatRuntimeStore): boolean {
  return threadScopedOverride("reasoningEnabled") !== undefined
    ? (globalThreadScopedDefaults?.reasoningEnabled ?? state.reasoningEnabled)
    : state.reasoningEnabled;
}

function loadEstablishedReasoningMode(
  state: ChatRuntimeStore,
  requireLoad = false,
): { enabled: boolean } | null {
  const loaded = loadedModelReasoningMode;
  if (
    loaded !== null &&
    sameCheckpointIdentity(loaded.checkpoint, state.params.checkpoint) &&
    loaded.reasoningMutationVersion ===
      scalarSettingMutationVersions.reasoningEnabled &&
    (!requireLoad || loaded.fromLoad)
  ) {
    return { enabled: loaded.enabled };
  }
  return null;
}

function qwenMigrationThinkingOn(
  settings: PersistedChatSettings,
  state: ChatRuntimeStore,
  reasoningMutationVersion = scalarSettingMutationVersions.reasoningEnabled,
): boolean {
  if (state.reasoningAlwaysOn) {
    return true;
  }
  // supportsReasoning starts false: trust it only after status for this checkpoint.
  const statusSeen = sameCheckpointIdentity(
    loadedModelReasoningMode?.checkpoint,
    state.params.checkpoint,
  );
  if (statusSeen && !state.supportsReasoning) {
    return false;
  }
  const established = loadEstablishedReasoningMode(state, true);
  if (established) {
    return established.enabled;
  }
  return settings.reasoningEnabled !== undefined &&
    scalarSettingMutationVersions.reasoningEnabled === reasoningMutationVersion
    ? settings.reasoningEnabled
    : installationReasoningEnabled(state);
}

function qwenMigrationRemembersPerModel(
  settings: PersistedChatSettings,
  state: ChatRuntimeStore,
  rememberParamsPerModelMutationVersion =
    scalarSettingMutationVersions.rememberParamsPerModel,
): boolean {
  return settings.rememberParamsPerModel !== undefined &&
    scalarSettingMutationVersions.rememberParamsPerModel ===
      rememberParamsPerModelMutationVersion
    ? settings.rememberParamsPerModel
    : state.rememberParamsPerModel;
}

const QWEN_MIGRATION_DECISION_FIELDS = [
  "activePreset",
  "activePresetSource",
  "reasoningEnabled",
  "rememberParamsPerModel",
  "inferenceParamsByModel",
] as const satisfies ReadonlyArray<keyof PersistedChatSettings>;

// Raw, not sanitized: the server tests `key in current` against stored data.
function qwenMigrationHasUnfenceableField(
  rawSettings: unknown,
  sanitized: PersistedChatSettings,
): boolean {
  const raw =
    typeof rawSettings === "object" && rawSettings !== null
      ? (rawSettings as Record<string, unknown>)
      : {};
  return QWEN_MIGRATION_DECISION_FIELDS.some(
    (field) => Object.hasOwn(raw, field) && sanitized[field] === undefined,
  );
}

function qwenMigrationExpectedAbsent(
  rawSettings: unknown,
): Array<keyof PersistedChatSettings> {
  const raw =
    typeof rawSettings === "object" && rawSettings !== null
      ? (rawSettings as Record<string, unknown>)
      : {};
  return QWEN_MIGRATION_DECISION_FIELDS.filter(
    (field) => !Object.hasOwn(raw, field),
  );
}

function qwenMigrationExpectedAbsentPaths(
  rawSettings: unknown,
  patch: PersistedChatSettings,
): Array<[keyof PersistedChatSettings, string]> {
  const nested = (field: keyof PersistedChatSettings): Record<string, unknown> =>
    typeof rawSettings === "object" && rawSettings !== null
      ? ((rawSettings as Record<string, unknown>)[field] as
          | Record<string, unknown>
          | undefined) ?? {}
      : {};
  const paths: Array<[keyof PersistedChatSettings, string]> = [];
  if (patch.inferenceParams !== undefined) {
    const global = nested("inferenceParams");
    for (const field of ["topK", "repetitionPenalty"] as const) {
      if (!Object.hasOwn(global, field)) {
        paths.push(["inferenceParams", field]);
      }
    }
  }
  // Fence the exact-key row too, else another tab's newer row is overwritten.
  const stored = nested("inferenceParamsByModel");
  for (const modelId of Object.keys(patch.inferenceParamsByModel ?? {})) {
    if (!Object.hasOwn(stored, modelId)) {
      paths.push(["inferenceParamsByModel", modelId]);
    }
  }
  return paths;
}

/** Undefined means the read failed, so nothing may migrate. */
async function savedSamplingForMigration(
  checkpoint: string,
): Promise<SavedSampling | null | undefined> {
  try {
    // On demand: a static import would join the startup bundle.
    const { readSavedSampling } = await import("../api/model-sampling-defaults-api");
    return await readSavedSampling(checkpoint);
  } catch {
    return undefined;
  }
}

function applyLegacyQwenDefaultsAfterPresetChange(
  ownedGlobalCheckpoint: string | null,
  migrateOwnedGlobalAlongsideModelMemory: boolean,
  savedSampling: SavedSampling | null,
): void {
  useChatRuntimeStore.setState((state) => {
    if (
      !state.settingsHydrated ||
      state.activePresetSource !== "builtin-default"
    ) {
      return state;
    }
    const checkpoint = state.params.checkpoint;
    const includeOwnedGlobal = sameCheckpointIdentity(
      ownedGlobalCheckpoint,
      checkpoint,
    );
    const localSettings = localQwenMigrationSettings(state);
    const migration = migrateLegacyQwenDefaults(
      localSettings,
      checkpoint,
      qwenMigrationThinkingOn(localSettings, state),
      includeOwnedGlobal,
      migrateOwnedGlobalAlongsideModelMemory,
      savedSampling,
    );
    if (!migration.patch) return state;

    const activeModelId = migration.migratedModelIds.find(
      (modelId) => sameCheckpointIdentity(modelId, checkpoint),
    );
    const activePatch = activeModelId
      ? migration.patch.inferenceParamsByModel?.[activeModelId]
      : migration.patch.inferenceParams;
    if (activePatch) {
      noteThreadScopedDefaults(activePatch);
    }
    return {
      ...(migration.settings.inferenceParamsByModel
        ? { paramsByModel: migration.settings.inferenceParamsByModel }
        : {}),
      ...(activePatch
        ? {
            params: capParamsToLoadedContext(
              state,
              restoreThreadScopedParams({
                ...state.params,
                ...activePatch,
              }),
            ),
          }
        : {}),
    };
  });
}

/** After a migration raced a local edit, adopt only the fields the user did not touch. */
function adoptMigratedFieldsAfterLocalEdit(
  patch: PersistedChatSettings,
  checkpoint: string,
  versionsBefore: Record<PersistedInferenceParamKey, number>,
): void {
  const migratedRow =
    patch.inferenceParamsByModel?.[checkpoint] ?? patch.inferenceParams;
  if (migratedRow === undefined) {
    return;
  }
  useChatRuntimeStore.setState((state) => {
    const nextParams = { ...state.params };
    let changed = false;
    for (const [key, value] of Object.entries(migratedRow)) {
      const field = key as PersistedInferenceParamKey;
      if (
        versionsBefore[field] === undefined ||
        inferenceParamMutationVersions()[field] !== versionsBefore[field] ||
        nextParams[field] === value
      ) {
        continue;
      }
      (nextParams as Record<string, unknown>)[field] = value;
      changed = true;
    }
    if (!changed) {
      return state;
    }
    const storedRow = state.paramsByModel[checkpoint];
    return {
      // Applying a thread pin bumps no mutation version, so re-cap here.
      params: capParamsToLoadedContext(
        state,
        restoreThreadScopedParams(nextParams),
      ),
      ...(storedRow
        ? {
            paramsByModel: {
              ...state.paramsByModel,
              [checkpoint]: { ...storedRow, ...migratedRow },
            },
          }
        : {}),
    };
  });
}

async function retryLegacyQwenDefaultsAfterPresetChange(
  ownedGlobalCheckpoint: string | null,
  migrateOwnedGlobalAlongsideModelMemory: boolean,
): Promise<void> {
  try {
    await flushPendingChatSettings();
    // A write outlasting the flush timeout could land after this CAS, restoring the legacy row.
    if (!settingsWritesAreDrained()) {
      // Bounded: a refused patch is reflushed each pass, so unbounded rearm loops offline.
      if (qwenMigrationRearmsWhileBlocked < QWEN_MIGRATION_MAX_REARMS) {
        qwenMigrationRearmsWhileBlocked += 1;
        void inflightFlush.catch(() => undefined).then(() => {
          scheduleLegacyQwenDefaultsRetry(
            ownedGlobalCheckpoint,
            migrateOwnedGlobalAlongsideModelMemory,
          );
        });
      }
      return;
    }
    qwenMigrationRearmsWhileBlocked = 0;
    const state = useChatRuntimeStore.getState();
    if (
      !state.settingsHydrated ||
      state.activePresetSource !== "builtin-default"
    ) {
      return;
    }
    const checkpoint = state.params.checkpoint;
    const [confirmedRaw, savedSampling] = await Promise.all([
      getChatSettings(),
      savedSamplingForMigration(checkpoint),
    ]);
    if (savedSampling === undefined) return;
    const confirmed = sanitizeChatSettings(confirmedRaw);
    const confirmedState = useChatRuntimeStore.getState();
    if (
      !confirmedState.settingsHydrated ||
      confirmedState.activePresetSource !== "builtin-default" ||
      confirmedState.params.checkpoint !== checkpoint
    ) {
      return;
    }
    const includeOwnedGlobal = sameCheckpointIdentity(
      ownedGlobalCheckpoint,
      checkpoint,
    );
    const migration = migrateLegacyQwenDefaults(
      confirmed,
      checkpoint,
      qwenMigrationThinkingOn(confirmed, confirmedState),
      includeOwnedGlobal,
      migrateOwnedGlobalAlongsideModelMemory &&
        !qwenMigrationRemembersPerModel(confirmed, confirmedState),
      savedSampling,
    );
    if (!migration.patch) return;
    if (qwenMigrationHasUnfenceableField(confirmedRaw, confirmed)) return;
    const presetSourceBeforeWrite = activePresetSourceMutationVersion;
    const paramVersionsBeforeWrite = { ...inferenceParamMutationVersions() };
    const persisted = await savePersistedChatSettingsPatchIfCurrent(
      confirmed,
      migration.patch,
      qwenMigrationExpectedAbsent(confirmedRaw),
      qwenMigrationExpectedAbsentPaths(confirmedRaw, migration.patch),
    );
    if (
      persisted.applied &&
      sameCheckpointIdentity(
        useChatRuntimeStore.getState().params.checkpoint,
        checkpoint,
      )
    ) {
      if (activePresetSourceMutationVersion === presetSourceBeforeWrite) {
        applyLegacyQwenDefaultsAfterPresetChange(
          ownedGlobalCheckpoint,
          migrateOwnedGlobalAlongsideModelMemory,
          savedSampling,
        );
      } else if (
        migration.patch &&
        useChatRuntimeStore.getState().activePresetSource !== "custom"
      ) {
        adoptMigratedFieldsAfterLocalEdit(
          migration.patch,
          checkpoint,
          paramVersionsBeforeWrite,
        );
      }
    }
  } catch {
    warnSettingsPersistenceFailure();
  }
}

let qwenMigrationInFlight: Promise<void> | null = null;

const QWEN_MIGRATION_BARRIER_TIMEOUT_MS = 2000;

const QWEN_MIGRATION_MAX_REARMS = 3;
let qwenMigrationRearmsWhileBlocked = 0;

export async function awaitPendingQwenDefaultsMigration(): Promise<void> {
  if (qwenMigrationInFlight === null) return;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      followPendingQwenDefaultsMigrations(),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, QWEN_MIGRATION_BARRIER_TIMEOUT_MS);
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

async function followPendingQwenDefaultsMigrations(): Promise<void> {
  let pending = qwenMigrationInFlight;
  while (pending) {
    await pending;
    pending = qwenMigrationInFlight;
  }
}

let qwenDefaultsRetryScheduled = false;
let qwenDefaultsRetryOwnedGlobalCheckpoint: string | null = null;
let qwenDefaultsRetryOwnedGlobalCheckpointConflicted = false;
let qwenDefaultsRetryMigratesOwnedGlobalAlongsideModelMemory = false;

function scheduleLegacyQwenDefaultsRetry(
  ownedGlobalCheckpoint: string | null,
  migrateOwnedGlobalAlongsideModelMemory = ownedGlobalCheckpoint !== null,
): void {
  if (ownedGlobalCheckpoint !== null) {
    if (
      qwenDefaultsRetryOwnedGlobalCheckpoint !== null &&
      !sameCheckpointIdentity(
        qwenDefaultsRetryOwnedGlobalCheckpoint,
        ownedGlobalCheckpoint,
      )
    ) {
      qwenDefaultsRetryOwnedGlobalCheckpointConflicted = true;
    } else if (!qwenDefaultsRetryOwnedGlobalCheckpointConflicted) {
      qwenDefaultsRetryOwnedGlobalCheckpoint = ownedGlobalCheckpoint;
    }
  }
  qwenDefaultsRetryMigratesOwnedGlobalAlongsideModelMemory ||=
    migrateOwnedGlobalAlongsideModelMemory;
  if (qwenDefaultsRetryScheduled) {
    return;
  }
  qwenDefaultsRetryScheduled = true;
  // Publish when scheduling, or a send in between finds nothing to await.
  let settleMigration: () => void = () => undefined;
  const migration: Promise<void> = new Promise<void>((resolve) => {
    settleMigration = () => {
      if (qwenMigrationInFlight === migration) {
        qwenMigrationInFlight = null;
      }
      resolve();
    };
  });
  qwenMigrationInFlight = migration;
  queueMicrotask(() => {
    const scheduledOwnedGlobalCheckpoint =
      qwenDefaultsRetryOwnedGlobalCheckpointConflicted
        ? null
        : qwenDefaultsRetryOwnedGlobalCheckpoint;
    const migrateScheduledOwnedGlobalAlongsideModelMemory =
      qwenDefaultsRetryMigratesOwnedGlobalAlongsideModelMemory;
    qwenDefaultsRetryScheduled = false;
    qwenDefaultsRetryOwnedGlobalCheckpoint = null;
    qwenDefaultsRetryOwnedGlobalCheckpointConflicted = false;
    qwenDefaultsRetryMigratesOwnedGlobalAlongsideModelMemory = false;
    const state = useChatRuntimeStore.getState();
    if (
      !state.settingsHydrated ||
      state.activePresetSource !== "builtin-default"
    ) {
      settleMigration();
      return;
    }
    const localSettings = localQwenMigrationSettings(state);
    const includeOwnedGlobal = sameCheckpointIdentity(
      scheduledOwnedGlobalCheckpoint,
      state.params.checkpoint,
    );
    const hasLocalCandidate =
      migrateLegacyQwenDefaults(
        localSettings,
        state.params.checkpoint,
        qwenMigrationThinkingOn(localSettings, state),
        includeOwnedGlobal,
        migrateScheduledOwnedGlobalAlongsideModelMemory,
      ).patch !== null;
    const hasOwnedGlobalCandidate =
      includeOwnedGlobal && isPresenceBumpQwen(state.params.checkpoint);
    if (!hasLocalCandidate && !hasOwnedGlobalCandidate) {
      settleMigration();
      return;
    }
    void retryLegacyQwenDefaultsAfterPresetChange(
      scheduledOwnedGlobalCheckpoint,
      migrateScheduledOwnedGlobalAlongsideModelMemory,
    ).finally(settleMigration);
  });
}

function unloadedModelState() {
  return {
    activeGgufVariant: null,
    // Unknown, not null: null reads as "was evicted".
    residentCheckpoint: undefined,
    activeModelIsLocal: false,
    activeLoadId: null,
    activeNativePathToken: null,
    activeNativePathExpiresAtMs: null,
    loadedSampling: null,
    ...loadedContextFields(null),
    loadedEngine: "auto",
    loadedEnginePrecision: "auto",
    loadedEngineParallelism: "tensor",
    loadedEngineLaunch: DEFAULT_ENGINE_LAUNCH_FIELDS,
    modelRequiresTrustRemoteCode: false,
    contextUsage: null,
    supportsReasoning: false,
    reasoningAlwaysOn: false,
    reasoningStyle: "enable_thinking",
    supportsReasoningOff: false,
    reasoningEffortLevels: ["low", "medium", "high"],
    reasoningEffortDefault: null,
    supportsPreserveThinking: false,
    supportsTools: false,
    supportsBuiltinWebSearch: false,
    supportsBuiltinCodeExecution: false,
    supportsBuiltinImageGeneration: false,
    supportsBuiltinWebFetch: false,
    kvCacheDtype: null,
    mlxKvQuant: null,
    loadedMlxKvQuantRequested: null,
    mlxKvQuantReason: null,
    chatTemplateOverrideReason: null,
    mlxKvQuantNote: null,
    mlxInt8Prefill: false,
    loadedMlxInt8PrefillRequested: false,
    mlxAnePrefill: false,
    loadedMlxAnePrefillRequested: false,
    mlxFastVerify: false,
    loadedMlxFastVerifyRequested: false,
    mlxPreserveDtype: false,
    loadedMlxPreserveDtype: false,
    npuPowerMode: null,
    npuPrefillChunkLen: null,
    npuImgPreResize: null,
    mlxPleOffload: null,
    mlxExpertOffload: null,
    loadedMlxPleOffloadRequested: null,
    loadedMlxExpertOffloadRequested: null,
    loadedMlxPleOffload: null,
    loadedMlxExpertOffload: null,
    mlxPleOffloadReason: null,
    mlxExpertOffloadReason: null,
    loadedMlxOffloadDiskBytes: null,
    loadedKvCacheDtype: null,
    loadedEffectiveKvCacheDtype: null,
    speculativeType: readPersistedSpeculativeType(),
    loadedSpeculativeType: null,
    specFallbackReason: null,
    mmprojFallbackReason: null,
    loadedPlacement: null,
    specDrafterKind: null,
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
    loadedLlamaExtraArgs: null,
    nUbatch: null,
    loadedNUbatch: null,
    specDraftCacheDtype: null,
    loadedSpecDraftCacheDtype: null,
    loadMode: null,
    loadedLoadMode: null,
    ctxCheckpoints: null,
    loadedCtxCheckpoints: null,
    cacheRam: null,
    loadedCacheRam: null,
    engramPrecision: null,
    loadedEngramPrecision: null,
    tensorParallel: false,
    loadedTensorParallel: null,
    loadedDisableVision: null,
    disableVision: false,
    loadedVisionDisabledByUser: null,
    loadedVisionNeedsGpu: false,
    gpuMemoryMode: readPersistedGpuMemoryMode(),
    loadedGpuMemoryMode: null,
    loadedCpuFallback: false,
    gpuLayers: GPU_LAYERS_AUTO,
    loadedGpuLayers: null,
    nCpuMoe: 0,
    loadedNCpuMoe: null,
    splitRatio: null,
    loadedSplitRatio: null,
    ggufLayerCount: null,
    moeLayerCount: null,
    selectedGpuIds: null,
    selectedGpuIndexKind: null,
    loadedGpuIds: null,
    loadedGpuIndexKind: null,
    loadedIsMultimodal: false,
    loadedIsDiffusion: false,
    customContextLength: null,
    loadedCustomContextLength: null,
    defaultChatTemplate: null,
    chatTemplateOverride: null,
    loadedChatTemplateOverride: null,
    pendingImageEditReference: null,
  } satisfies Partial<ChatRuntimeStore>;
}

export const useChatRuntimeStore = create<ChatRuntimeStore>(withPillsPausedForResearch((set, get) => ({
  settingsHydrated: false,
  threadScopedSettingsPending: false,
  params: (() => {
    const persistedExternal = loadLastExternalCheckpoint();
    unownedCheckpointBeforeHydration = persistedExternal;
    return persistedExternal
      ? { ...DEFAULT_INFERENCE_PARAMS, checkpoint: persistedExternal }
      : DEFAULT_INFERENCE_PARAMS;
  })(),
  paramsByModel: {},
  rememberParamsPerModel: true,
  customPresets: [],
  activePreset: "Default",
  activePresetSource: getPresetSource("Default"),
  receivedPreset: null,
  presetEditedKeys: [],
  models: [],
  loras: [],
  loraRefresh: 0,
  loraInventorySettled: false,
  runningByThreadId: {},
  localRunByThreadId: {},
  runOwnerByThreadId: {},
  cancelByThreadId: {},
  serverCancelByThreadId: {},
  autoTitle: false,
  hfToken: useHfTokenStore.getState().token,
  modelsError: null,
  lastModelLoadError: null,
  failedModelLoad: null,
  ...unloadedModelState(),
  newChatModel: { ...NO_NEW_CHAT_MODEL, modelId: loadLastExternalCheckpoint() ?? "" },
  chatOwnsModel: false,
  loadedModels: [],
  reasoningEnabled: loadBool(CHAT_REASONING_ENABLED_KEY, true),
  reasoningEffort: "medium",
  lastOpenRouterChosenModel: null,
  preserveThinking: false,
  toolsEnabled: loadBool(CHAT_TOOLS_ENABLED_KEY, pillDefault("toolsEnabled")),
  keepModelsLoaded: false,
  localImageModelReady: false,
  localVideoModelReady: false,
  codeToolsEnabled: loadBool(CHAT_CODE_TOOLS_ENABLED_KEY, pillDefault("codeToolsEnabled")),
  codeToolsDeclinedUnderFullAccess: false,
  deepResearchEnabled:
    !INITIAL_FULL_ACCESS &&
    !createImageHoldsResearch() &&
    loadBool(CHAT_DEEP_RESEARCH_ENABLED_KEY, false),
  pillsUnderResearch: null,
  researchWebsitePolicy: loadResearchWebsitePolicy(),
  researchModelTimeoutSeconds: loadResearchModelTimeoutSeconds(),
  researchMcpSources: loadResearchMcpSources(),
  collapseHtmlArtifacts: loadBool(CHAT_COLLAPSE_HTML_ARTIFACTS_KEY, false),
  allowArtifactNetworkAccess: loadBool(
    CHAT_ALLOW_ARTIFACT_NETWORK_ACCESS_KEY,
    false,
  ),
  searchImages: loadBool(CHAT_SEARCH_IMAGES_KEY, false),
  codexFastMode: false,
  setCodexFastMode: (codexFastMode) => {
    captureThreadScopedEdit("codexFastMode", null, codexFastMode);
    set((state) => ({ codexFastMode, queuedSettingsEpoch: state.queuedSettingsEpoch + 1 }));
  },
  resetDraftChatSettings: () => {
    draftSamplingEdits.clear();
    // Flush first: the pending write reads the live value this clears.
    flushThreadScopedSettingsWrite();
    if (ownsUnsentTemporaryChat()) {
      forgetUnsentTemporaryChat();
      get().applyThreadScopedSettings(null, null);
    }
    temporaryPillEdits.clear();
    set((state) => clearDraftChatSettings(state, true));
  },
  mcpEnabledForChat: loadBool(CHAT_MCP_ENABLED_KEY, false),
  mcpChatServerIds: defaultChatApps(),
  confirmToolCalls:
    INITIAL_PERMISSION_MODE === "ask" || INITIAL_PERMISSION_MODE === "auto",
  bypassPermissions: INITIAL_FULL_ACCESS,
  permissionMode: INITIAL_PERMISSION_MODE,
  chatPermissionChoiceVersion: 0,
  chatFullAccessPreviousMode: null,
  chatFullAccessGrants: {},
  chatFullAccessPendingRunId: null,
  chatFullAccessThreadByRunId: {},
  sandboxLevel: loadSandboxLevel(),
  bypassConfirmOpen: false,
  alwaysAllowToolsBySession: loadAlwaysAllowed(),
  toolConfirmations: {},
  toolNetworkRequests: {},
  webFetchToolsEnabled: loadBool(CHAT_WEB_FETCH_TOOLS_ENABLED_KEY, false),
  ragEnabled: false,
  ragPanelHidden: false,
  ragPanelFileCount: 0,
  ragSource: loadRagSource(),
  projectAttachmentTarget: loadProjectAttachmentTarget(),
  projectAttachmentTargetByThread: {},
  ragMode: loadRagMode(),
  ragTopK: loadRagTopK(),
  ragAutoInject: loadRagAutoInject(),
  ragAutoInjectMinScore: loadRagNumber(
    CHAT_RAG_AUTOINJECT_MIN_SCORE_KEY,
    DEFAULT_RAG_AUTOINJECT_MIN_SCORE,
    { min: 0, max: 1 },
  ),
  ragOcrScanned: loadBool(CHAT_RAG_OCR_KEY, DEFAULT_RAG_OCR),
  ragCaptionFigures: loadBool(CHAT_RAG_CAPTION_KEY, DEFAULT_RAG_CAPTION),
  toolStatusByThreadId: {},
  toolLiveOutput: {},
  toolFullOutput: {},
  generatingStatus: null,
  activeDiffusionCanvasByThreadId: {},
  liveGenerationByThreadId: {},
  autoHealToolCalls: true,
  nudgeToolCalls: true,
  deduplicateToolCalls: true,
  autoCompactEnabled: DEFAULT_AUTO_COMPACT_ENABLED,
  autoCompactPercent: 0,
  autoCompactPercentByModel: {},
  chatAutoCompactPercent: null,
  chatAutoCompactThreadId: null,
  keepRunningWhenTabClosed: DEFAULT_KEEP_RUNNING_WHEN_TAB_CLOSED,
  maxToolCallsPerMessage: DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE,
  toolCallTimeout: 10,
  expandQuantizations: loadBool(CHAT_EXPAND_QUANTIZATIONS_KEY, true),
  showAllQuantizations: loadBool(CHAT_SHOW_ALL_QUANTIZATIONS_KEY, false),
  showMemoryBar: loadBool(CHAT_SHOW_MEMORY_BAR_KEY, false),
  pickerExpandLoaded: loadBool(PICKER_EXPAND_LOADED_KEY, false),
  pickerMonochromeIcons: loadBool(PICKER_MONOCHROME_ICONS_KEY, false),
  fitOnDeviceOnly: loadBool(MODELS_FIT_ON_DEVICE_ONLY_KEY, false),
  activeThreadId: null,
  activeThreadEpoch: 0,
  mcpChatEpoch: 0,
  projectMcpServerIds: undefined,
  queuedSettingsEpoch: 0,
  draftEpoch: 0,
  activeProjectId: null,
  incognito: false,
  draftMemoryOff: [],
  settingsPanelOpen: false,
  editingMessageId: null,
  pendingAudioBase64: null,
  pendingAudioName: null,
  contextUsageByThreadId: {},
  externalContextWindows: {},
  modelLoading: false,
  loadingModelPick: null,
  localPick: null,
  voiceMode: "off" as const,
  selectedVoiceModelId: migrateVoiceTtsModel(loadString(CHAT_VOICE_MODEL_ID_KEY, "")),
  selectedVoiceVariant: loadString(CHAT_VOICE_VARIANT_KEY, ""),
  selectedVoiceId: loadString(CHAT_VOICE_SAVED_ID_KEY, ""),
  selectedSttModelId: loadString(CHAT_STT_MODEL_ID_KEY, "") || VOICE_DEFAULT_STT_MODEL,
  selectedSttVariant: loadString(CHAT_STT_VARIANT_KEY, ""),
  selectedVadModelId: loadString(CHAT_VAD_MODEL_ID_KEY, "") || VOICE_DEFAULT_VAD_MODEL,
  vadSlotLoaded: false,
  sttSlotLoaded: false,
  voiceSlotLoading: false,
  voiceSlotLoaded: false,
  voiceTranscribing: false,
  voiceHearing: false,
  voiceOrbState: null,
  voiceOrbCollapsed: false,
  ensureVoiceSlotLoaded: null,
  hydratePersistedSettings: async () => {
    if (get().settingsHydrated) {
      return;
    }
    if (settingsHydrationPromise) {
      return settingsHydrationPromise;
    }
    settingsHydrationPromise = (async () => {
      const hydrationVersions = getSettingsHydrationVersions();
      try {
        const {
          settings,
          fromServer,
          persisted: settingsArePersisted,
        } = await loadChatSettingsWithLegacyImport();
        let confirmed: PersistedChatSettings | undefined;
        // An unsaved legacy merge exists only here; a server re-read would discard it.
        const unmigrated = (
          snapshot: PersistedChatSettings,
        ): QwenDefaultsMigration => ({
          settings: settingsArePersisted ? snapshot : settings,
          patch: null,
          migratedModelIds: [],
        });
        const checkpoint = get().params.checkpoint;
        const thinkingOn = qwenMigrationThinkingOn(
          settings,
          get(),
          hydrationVersions.scalarSettings.reasoningEnabled,
        );
        const globalBelongsToActiveCheckpoint =
          !sameCheckpointIdentity(modelLoadedBeforeHydration, checkpoint) &&
          modelLeftBeforeHydration === null &&
          !sameCheckpointIdentity(unownedCheckpointBeforeHydration, checkpoint);
        const remembersPerModel = qwenMigrationRemembersPerModel(
          settings,
          get(),
          hydrationVersions.scalarSettings.rememberParamsPerModel,
        );
        let migration = migrateLegacyQwenDefaults(
          settings,
          checkpoint,
          thinkingOn,
          globalBelongsToActiveCheckpoint,
          globalBelongsToActiveCheckpoint && !remembersPerModel,
        );
        let checkpointMovedDuringConfirm = false;
        if (fromServer && migration.patch) {
          try {
            const savedRead = savedSamplingForMigration(checkpoint);
            const confirmedRaw = await getChatSettings();
            confirmed = sanitizeChatSettings(confirmedRaw);
            const savedSampling = await savedRead;
            const confirmedState = get();
            const presetSourceUnchanged =
              activePresetSourceMutationVersion ===
                hydrationVersions.presets.activePresetSource &&
              confirmedState.activePresetSource === "builtin-default";
            checkpointMovedDuringConfirm =
              confirmedState.params.checkpoint !== checkpoint;
            migration =
              confirmedState.params.checkpoint === checkpoint &&
              presetSourceUnchanged &&
              savedSampling !== undefined
                ? migrateLegacyQwenDefaults(
                    confirmed,
                    checkpoint,
                    qwenMigrationThinkingOn(
                      confirmed,
                      confirmedState,
                      hydrationVersions.scalarSettings.reasoningEnabled,
                    ),
                    globalBelongsToActiveCheckpoint,
                    globalBelongsToActiveCheckpoint &&
                      !qwenMigrationRemembersPerModel(
                        confirmed,
                        confirmedState,
                        hydrationVersions.scalarSettings
                          .rememberParamsPerModel,
                      ),
                    savedSampling,
                  )
                : unmigrated(confirmed);
            if (
              migration.patch === null ||
              qwenMigrationHasUnfenceableField(confirmedRaw, confirmed)
            ) {
              migration = unmigrated(confirmed);
            }
            if (migration.patch) {
              const persisted = await savePersistedChatSettingsPatchIfCurrent(
                confirmed,
                migration.patch,
                qwenMigrationExpectedAbsent(confirmedRaw),
                qwenMigrationExpectedAbsentPaths(
                  confirmedRaw,
                  migration.patch,
                ),
              );
              migration = {
                ...migration,
                settings: persisted.settings,
                patch: persisted.applied ? migration.patch : null,
                migratedModelIds: persisted.applied
                  ? migration.migratedModelIds
                  : [],
              };
            }
          } catch {
            migration = unmigrated(confirmed ?? settings);
          }
        }
        const hydratedSettings = migration.settings;
        await readSavedSamplingOfMovableRows(hydratedSettings);
        let applied = false;
        set((state) => {
          if (state.settingsHydrated) {
            return state;
          }
          applied = true;
          const presetState = getHydratedPresetState(
            hydratedSettings,
            state,
            hydrationVersions.presets,
          );
          const nextState: Partial<ChatRuntimeStore> = {
            settingsHydrated: true,
            ...presetState,
            ...getHydratedSettingsState(
              hydratedSettings,
              state,
              hydrationVersions,
              presetState,
            ),
          };
          return nextState;
        });
        if (applied) {
          cacheHydratedSettings(hydratedSettings, hydrationVersions);
          mirroredSettingsHydrated = true;
          // Backfill only after an authoritative read, else it clobbers stored values.
          if (fromServer) backfillMirroredSettings(hydratedSettings);
          // After the backfill, so a startup edit wins over the stored value.
          flushPreHydrationSettings();
          if (checkpointMovedDuringConfirm) {
            scheduleLegacyQwenDefaultsRetry(null);
          }
          replayUnconfirmedThreadSettings();
        }
      } catch {
        // Mark hydrated so later setParams calls reach saveSettingsPatch, which toasts.
        warnSettingsPersistenceFailure();
        mirroredSettingsHydrated = true;
        flushPreHydrationSettings();
        replayUnconfirmedThreadSettings();
        set({ settingsHydrated: true });
      } finally {
        settingsHydrationPromise = null;
      }
    })();
    return settingsHydrationPromise;
  },
  beginModelLoading: (phase) => {
    const lease = chatModelLifecycleGate.tryAcquire(phase);
    if (lease !== null) {
      set({ modelLoading: true });
    }
    return lease;
  },
  endModelLoading: (lease) => {
    if (chatModelLifecycleGate.release(lease)) {
      set({ modelLoading: false });
      const { checkpoint } = get().params;
      if (!checkpoint) return;
      const threadId = threadScopedSettingsThreadId;
      if (threadId !== null && chatsBegunDuringLoad.delete(threadId)) scheduleThreadScopedSettingsWrite(threadId);
      if (chatsBegunDuringLoad.size) saveChatsLeftDuringLoad(checkpoint);
    }
  },
  setLoadingModelPick: (pick) =>
    set((state) => {
      const undone = undoLoadEdits(state);
      const { activePresetSource, presetEditedKeys } = { ...state, ...undone };
      if (pick) loadEdits = { before: {}, presetPicked: false, policy: { activePresetSource, presetEditedKeys } };
      return {
        ...undone,
        loadingModelPick: pick
          ? { ...pick, selectionSuperseded: false }
          : null,
      };
    }),
  clearLoadingModelPick: (expected) =>
    set((state) => {
      const current = state.loadingModelPick;
      if (
        !current ||
        current.id !== expected.id ||
        current.ggufVariant !== expected.ggufVariant ||
        current.nativePathToken !== expected.nativePathToken
      ) {
        return state;
      }
      return { ...undoLoadEdits(state), loadingModelPick: null };
    }),
  setVoiceMode: (voiceMode) =>
    set(
      voiceMode === "off"
        ? { voiceMode, voiceOrbCollapsed: false, voiceHearing: false }
        : { voiceMode },
    ),
  setVoiceHearing: (voiceHearing) => set({ voiceHearing }),
  setVoiceOrbState: (voiceOrbState) => set({ voiceOrbState }),
  setVoiceOrbCollapsed: (voiceOrbCollapsed) => set({ voiceOrbCollapsed }),
  setEnsureVoiceSlotLoaded: (ensureVoiceSlotLoaded) => set({ ensureVoiceSlotLoaded }),
  setSelectedVoiceModelId: (selectedVoiceModelId, selectedVoiceVariant = "") =>
    set(() => {
      saveString(CHAT_VOICE_MODEL_ID_KEY, selectedVoiceModelId);
      saveString(CHAT_VOICE_VARIANT_KEY, selectedVoiceVariant);
      return { selectedVoiceModelId, selectedVoiceVariant };
    }),
  setSelectedVoiceId: (selectedVoiceId) =>
    set(() => {
      saveString(CHAT_VOICE_SAVED_ID_KEY, selectedVoiceId);
      return { selectedVoiceId };
    }),
  setSelectedSttModelId: (selectedSttModelId, selectedSttVariant = "") =>
    set(() => {
      saveString(CHAT_STT_MODEL_ID_KEY, selectedSttModelId);
      saveString(CHAT_STT_VARIANT_KEY, selectedSttVariant);
      return { selectedSttModelId, selectedSttVariant, sttSlotLoaded: false };
    }),
  setSelectedVadModelId: (selectedVadModelId) =>
    set(() => {
      saveString(CHAT_VAD_MODEL_ID_KEY, selectedVadModelId);
      return { selectedVadModelId, vadSlotLoaded: false };
    }),
  setVadSlotLoaded: (vadSlotLoaded) => set({ vadSlotLoaded }),
  setSttSlotLoaded: (sttSlotLoaded) => set({ sttSlotLoaded }),
  setVoiceSlotLoading: (voiceSlotLoading) => set({ voiceSlotLoading }),
  setVoiceSlotLoaded: (voiceSlotLoaded) => set({ voiceSlotLoaded }),
  setVoiceTranscribing: (voiceTranscribing) => set({ voiceTranscribing }),
  setModelRequiresTrustRemoteCode: (modelRequiresTrustRemoteCode) =>
    set({ modelRequiresTrustRemoteCode }),
  setParams: (params, options) => {
    set((state) => {
      const checkpointChanged = state.params.checkpoint !== params.checkpoint;
      const fromModelDefaults = options?.fromModelDefaults === true;
      const outgoing = checkpointChanged
        ? rememberOutgoingModel(state, state.params)
        : null;
      notePresetOnLoad(state, params.checkpoint, checkpointChanged, fromModelDefaults);
      // An interactive local load reaches setCheckpoint only later, so replay here or the switch never restores the model's own settings.
      noteLoadedContext(params.checkpoint, options?.maxTokensCap);
      const replayed = checkpointChanged || fromModelDefaults;
      const incomingParams = fromModelDefaults
        ? { ...params, minPMode: withoutActiveThreadParams(state, params).minPMode }
        : params;
      if (checkpointChanged && options?.trackQueuedSettings !== false) receivedTokenLimit = null;
      const deferred = checkpointChanged && options?.trackQueuedSettings !== false
        ? takeDeferredPreset(state, params.checkpoint)
        : undefined;
      const loadBase =
        checkpointChanged && fromModelDefaults && options?.trackQueuedSettings !== false
          ? withSelectedPreset(
              state,
              incomingParams,
              (outgoing ?? state.paramsByModel)[params.checkpoint],
            )
          : incomingParams;
      const limit = fromModelDefaults && !checkpointChanged
        ? liveReceivedLimit(state, options?.maxTokensCap)
        : undefined;
      const nextParams = getReplayedParams(
        state.rememberParamsPerModel,
        rowsForQuant(state, outgoing ?? state.paramsByModel, params.checkpoint, options?.ggufVariant),
        deferred ? { ...loadBase, ...deferred.values }
          : limit !== undefined ? { ...loadBase, maxTokens: limit } : loadBase,
        params.checkpoint,
        replayed,
        options?.maxTokensCap ?? (replayed ? externalDisplayCap(params.checkpoint) ?? undefined : undefined),
      );
      if (fromModelDefaults && !checkpointChanged && loadEdits) {
        Object.assign(nextParams, shownParams(state, Object.keys(loadEdits.before)));
      }
      const effective = replayed
        ? restoreThreadScopedParams(nextParams)
        : nextParams;
      if (!replayed && options?.fromThinkingMode !== true && !threadCapturesSampling()) {
        for (const key of draftSamplingEdits.keys()) {
          if (effective[key] !== state.params[key]) draftSamplingEdits.set(key, effective[key]);
        }
      }
      const changedParams = getChangedInferenceParams(
        nextParams,
        state.params,
        !fromModelDefaults,
        options?.minPChoiceEdited === true,
      );
      const queuedSettingsChanged =
        options?.minPChoiceEdited === true ||
        shouldAdvanceQueuedSettingsEpoch(
          state.params,
          effective,
          options?.trackQueuedSettings !== false,
        );
      const persistingGlobally = options?.persist !== false &&
        (state.settingsHydrated || (!fromModelDefaults && !options?.fromPreset));
      const sharedParams =
        options?.persist !== false
          ? withoutCapturedThreadEdits(changedParams, fromModelDefaults)
          : changedParams;
      if (fromModelDefaults && hasReceivedLimit(state, nextParams.checkpoint)) {
        delete sharedParams.maxTokens;
      }
      if (options?.pinsSampling === true && options?.persist !== false) {
        for (const key of RECOMMENDED_SAMPLING_KEYS) captureThreadScopedEdit(key);
      }
      const fromPreset = options?.fromPreset === true;
      if (fromPreset && state.modelLoading && options.persist !== false && threadCapturesSampling()) {
        for (const key of NEW_CHAT_PARAM_KEYS) captureThreadScopedEdit(key, null, nextParams[key]);
      }
      if (fromPreset || (!fromModelDefaults && sharedParams.maxTokens !== undefined)) {
        receivedTokenLimit = null;
      }
      if (fromPreset) {
        draftSamplingEdits.clear();
        deferredPreset = null;
        presetForgottenKeys = presetPickForgetsKeys(state.params);
      }
      const editsModel = options?.persist !== false && !fromModelDefaults;
      if (editsModel && !checkpointChanged && (fromPreset || SAVED_SAMPLING_KEYS.some((key) => key in changedParams))) {
        samplingEditVersion++;
      }
      const editedModel =
        editsModel && !checkpointChanged && options?.fromThinkingMode !== true
          ? modelForEdits(state)
          : nextParams.checkpoint;
      if (editedModel !== nextParams.checkpoint) noteLoadEdits(state, sharedParams, fromPreset);
      const paramsByModel = fromPreset
        ? forgetModelParams(state, outgoing, editedModel)
        : getParamsByModelAfterEdit(
            state,
            outgoing,
            { ...nextParams, checkpoint: editedModel },
            sharedParams,
            editsModel,
          );
      if (persistingGlobally) {
        persistParamEdit(
          sharedParams,
          state,
          checkpointChanged || fromPreset ? null : paramsByModel,
          editedModel,
          fromModelDefaults || options?.fromThinkingMode === true,
          fromPreset ? { values: nextParams, pinsSampling: options?.pinsSampling === true } : undefined,
        );
        noteThreadScopedDefaults(sharedParams);
      } else if (fromModelDefaults && !state.settingsHydrated) {
        noteModelDefaultsBeforeHydration(
          nextParams.checkpoint,
          options?.migrateOwnedGlobalQwenDefaults === true,
        );
      }
      return {
        params: effective,
        ...(state.receivedPreset && !fromModelDefaults && !checkpointChanged &&
          !isSamePresetConfig(state.params, effective) ? { receivedPreset: null } : {}),
        ...deferred?.policy,
        ...(paramsByModel ? { paramsByModel } : {}),
        ...(queuedSettingsChanged
          ? { queuedSettingsEpoch: state.queuedSettingsEpoch + 1 }
          : {}),
        ...(checkpointChanged
          ? { contextUsage: null, contextUsageByThreadId: {} }
          : {}),
      };
    });
    if (options?.fromModelDefaults === true) {
      const retryState = get();
      const ownsPersistedGlobal =
        options.migrateOwnedGlobalQwenDefaults === true;
      scheduleLegacyQwenDefaultsRetry(
        ownsPersistedGlobal ? params.checkpoint : null,
        ownsPersistedGlobal && !retryState.rememberParamsPerModel,
      );
    }
  },
  setCustomPresets: (customPresets) =>
    set((state) => {
      customPresetsMutationVersion += 1;
      // Only changed names: another window may have saved presets this list never saw.
      const names = new Set(customPresets.map((preset) => preset.name));
      const editCustomPresets: Record<string, Preset | null> = {};
      for (const preset of state.customPresets) {
        if (!names.has(preset.name)) editCustomPresets[preset.name] = null;
      }
      for (const preset of customPresets) {
        if (!state.customPresets.includes(preset)) {
          editCustomPresets[preset.name] = preset;
        }
      }
      if (hasKeys(editCustomPresets)) saveSettingsPatch({ editCustomPresets });
      return { customPresets };
    }),
  setActivePreset: (activePreset) =>
    set(() => {
      activePresetMutationVersion += 1;
      saveSettingsPatch({ activePreset });
      return { activePreset };
    }),
  setActivePresetSource: (activePresetSource, editedKey) => {
    let returnedToBuiltInDefault = false;
    if (editedKey) ownUnsentTemporaryChat();
    const threadId = settingsChatId();
    const chatKey =
      editedKey && threadId !== null && threadCapturesSampling() && isThreadScopedParamKey(editedKey)
        ? editedKey
        : undefined;
    if (threadId !== null && threadCapturesSampling()) {
      if (activePresetSource !== "modified") {
        setChatEditedSamplingKeys(threadId, new Set());
        for (const marker of Object.values(THREAD_SAMPLING_EDIT_MARKERS)) {
          captureThreadScopedEdit(marker, null, false);
        }
      } else if (chatKey) {
        // Unsent temporary chats share one id: only markers moving with the chat record edits.
        if (threadId !== UNSENT_TEMPORARY_CHAT) {
          setChatEditedSamplingKeys(threadId, chatEditedSamplingKeys(threadId).add(chatKey));
        }
        captureThreadScopedEdit(THREAD_SAMPLING_EDIT_MARKERS[chatKey], null, true);
        captureThreadScopedEdit(chatKey, null, get().params[chatKey]);
      }
    } else if (editedKey && isThreadScopedParamKey(editedKey)) {
      // The setParams that follows records the new value.
      draftSamplingEdits.set(editedKey, get().params[editedKey]);
      draftEditsThreadId = threadId;
    }
    const heldKey = chatKey ? undefined : editedKey;
    set((state) => {
      returnedToBuiltInDefault =
        activePresetSource === "builtin-default" &&
        state.activePresetSource !== "builtin-default";
      activePresetSourceMutationVersion += 1;
      const presetEditedKeys = heldPresetEditedKeys(
        state.activePreset,
        activePresetSource,
        [
          ...state.presetEditedKeys,
          ...(heldKey ? [heldKey] : []),
        ],
      );
      saveSettingsPatch({
        activePresetSource,
        presetEditedKeys: presetEditedKeysPatch(activePresetSource, heldKey),
      });
      return {
        activePresetSource, presetEditedKeys,
        receivedPreset: activePresetSource === "modified" ? state.receivedPreset : null,
      };
    });
    if (returnedToBuiltInDefault) {
      scheduleLegacyQwenDefaultsRetry(
        useChatRuntimeStore.getState().params.checkpoint,
      );
    }
  },
  releasePresetEditedKeys: (keys) => {
    for (const key of draftSamplingEdits.keys()) {
      if (keys.includes(key)) draftSamplingEdits.delete(key);
    }
    const threadId = settingsChatId();
    if (threadId !== null && threadCapturesSampling()) {
      const edited = chatEditedSamplingKeys(threadId);
      for (const key of keys) {
        edited.delete(key);
        if (get().modelLoading && isThreadScopedParamKey(key)) {
          captureThreadScopedEdit(key, null, get().params[key]);
        }
        if (isRecommendedSamplingKey(key) && isThreadScopedParamKey(key)) {
          captureThreadScopedEdit(THREAD_SAMPLING_EDIT_MARKERS[key], null, false);
        }
      }
      setChatEditedSamplingKeys(threadId, edited);
    }
    set((state) => {
      if (getPresetSource(state.activePreset) === "custom") return state;
      const released = state.presetEditedKeys.filter((key) => keys.includes(key));
      if (released.length === 0) return state;
      if (released.includes("maxTokens")) receivedTokenLimit = null;
      const releasedHolds = keptKeysMap(released, false);
      saveSettingsPatch({ presetEditedKeys: releasedHolds });
      // Release holds even for sliders already at recommendation, which sent no edit.
      const values: PersistedInferenceParams = {};
      for (const key of released) {
        if (threadCapturesSampling() && isThreadScopedParamKey(key)) continue;
        setInferenceParam(values as InferenceParams, key, state.params[key]);
        if (key === "minP") values.minPMode = state.params.minPMode;
      }
      broadcastParamEdit(modelForEdits(state), values, releasedHolds);
      return {
        receivedPreset: null,
        presetEditedKeys: state.presetEditedKeys.filter(
          (key) => !keys.includes(key),
        ),
      };
    });
  },
  setModels: (models) =>
    set((state) => ({ models: shareRows(state.models, models) })),
  setLoras: (loras) =>
    set((state) => ({
      loras: shareRows(state.loras, loras),
      loraRefresh: state.loraRefresh + 1,
      loraInventorySettled: true,
    })),
  setThreadRunning: (threadId, running, options) =>
    set((state) => {
      const next = { ...state.runningByThreadId };
      const nextLocal = { ...state.localRunByThreadId };
      const nextOwner = { ...state.runOwnerByThreadId };
      const owners = state.runOwnerByThreadId[threadId] ?? [];
      const local = options?.local !== false;
      if (running) {
        next[threadId] = true;
        if (options?.owner) {
          nextOwner[threadId] = [...owners, { owner: options.owner, local }];
        }
        // A local owner keeps the key counted, so an external run must not clear it.
        if (local) {
          nextLocal[threadId] = true;
        } else if (!owners.some((o) => o.local)) {
          delete nextLocal[threadId];
        }
      } else {
        const remaining = options?.owner
          ? owners.filter((o) => o.owner !== options.owner)
          : [];
        if (options?.owner && remaining.length === owners.length) return state;
        if (!options?.owner && owners.length > 0) return state;
        if (remaining.length > 0) {
          nextOwner[threadId] = remaining;
          if (remaining.some((o) => o.local)) {
            nextLocal[threadId] = true;
          } else {
            delete nextLocal[threadId];
          }
        } else {
          delete next[threadId];
          delete nextLocal[threadId];
          delete nextOwner[threadId];
        }
      }
      return {
        runningByThreadId: next,
        localRunByThreadId: nextLocal,
        runOwnerByThreadId: nextOwner,
      };
    }),
  adoptDefaultThreadRun: (threadId) =>
    set((state) => {
      const key = "__default";
      if (!threadId || threadId === key) return state;
      // First turns can share "__default"; a move could hand over a sibling's handle.
      if ((state.runOwnerByThreadId[key]?.length ?? 0) > 1) return state;
      const moved: Partial<ChatRuntimeStore> = {};
      const move = <T,>(
        map: Record<string, T>,
        name: keyof ChatRuntimeStore,
      ) => {
        const entry = map[key];
        if (entry === undefined || map[threadId] !== undefined) return;
        const next = { ...map };
        delete next[key];
        next[threadId] = entry;
        (moved as Record<string, unknown>)[name as string] = next;
      };
      move(state.runningByThreadId, "runningByThreadId");
      move(state.localRunByThreadId, "localRunByThreadId");
      move(state.runOwnerByThreadId, "runOwnerByThreadId");
      move(state.cancelByThreadId, "cancelByThreadId");
      move(state.serverCancelByThreadId, "serverCancelByThreadId");
      move(state.toolStatusByThreadId, "toolStatusByThreadId");
      move(
        state.activeDiffusionCanvasByThreadId,
        "activeDiffusionCanvasByThreadId",
      );
      move(state.liveGenerationByThreadId, "liveGenerationByThreadId");
      // Its parked calls too, or the row never trades its spinner for the approval mark.
      if (moved.runningByThreadId) {
        const confirmations = adoptFirstTurnConfirmations(
          state.toolConfirmations,
          threadId,
        );
        if (confirmations) moved.toolConfirmations = confirmations;
      }
      return Object.keys(moved).length > 0 ? moved : state;
    }),
  runKeyForOwner: (fallbackKey, owner) => {
    for (const [key, entries] of Object.entries(get().runOwnerByThreadId)) {
      if (entries.some((e) => e.owner === owner)) return key;
    }
    return fallbackKey;
  },
  registerThreadCancel: (threadId, cancel) =>
    set((state) => {
      const next = { ...state.cancelByThreadId };
      next[threadId] = cancel;
      return { cancelByThreadId: next };
    }),
  clearThreadCancel: (threadId, cancel) =>
    set((state) => {
      if (!(threadId in state.cancelByThreadId)) return state;
      if (cancel && state.cancelByThreadId[threadId] !== cancel) return state;
      const next = { ...state.cancelByThreadId };
      delete next[threadId];
      return { cancelByThreadId: next };
    }),
  registerThreadServerCancel: (threadId, cancel) =>
    set((state) => {
      const next = { ...state.serverCancelByThreadId };
      next[threadId] = [...(state.serverCancelByThreadId[threadId] ?? []), cancel];
      return { serverCancelByThreadId: next };
    }),
  clearThreadServerCancel: (threadId, cancel) =>
    set((state) => {
      const current = state.serverCancelByThreadId[threadId];
      if (current === undefined) return state;
      const remaining =
        cancel === undefined ? [] : current.filter((c) => c !== cancel);
      if (remaining.length === current.length) return state;
      const next = { ...state.serverCancelByThreadId };
      if (remaining.length > 0) {
        next[threadId] = remaining;
      } else {
        delete next[threadId];
      }
      return { serverCancelByThreadId: next };
    }),
  setAutoTitle: (autoTitle) =>
    set((state) => {
      setScalarSettingVersion("autoTitle", autoTitle, state.autoTitle);
      return { autoTitle };
    }),
  setHfToken: (hfToken) => useHfTokenStore.getState().setToken(hfToken),
  setModelsError: (modelsError) => set({ modelsError }),
  setLastModelLoadError: (lastModelLoadError) => set({ lastModelLoadError }),
  setFailedModelLoad: (failedModelLoad) => set({ failedModelLoad }),
  setCheckpoint: (modelId, ggufVariant, options) => {
    modelId = withoutNamedQuant(modelId, ggufVariant);
    let scheduleQwenMigration = false;
    set((state) => {
      const clampsDeepResearch =
        isExternalModelId(modelId) && !externalModelSupportsStudioTools(modelId);
      const checkpointChanged = state.params.checkpoint !== modelId;
      const newChatModelId = state.newChatModel.modelId;
      const setsNewChatModel = (options?.pickedInChat ?? state.chatOwnsModel)
        ? newChatModelId === "" && !isExternalModelId(modelId)
        : checkpointChanged ||
          (newChatModelId === modelId &&
            (state.newChatModel.ggufVariant === null ||
              state.newChatModel.ggufVariant === state.activeGgufVariant));
      if (setsNewChatModel) saveLastExternalCheckpoint(isExternalModelId(modelId) ? modelId : null);
      if (checkpointChanged && !state.settingsHydrated) {
        unownedCheckpointBeforeHydration = modelId;
      }
      scheduleQwenMigration = checkpointChanged && state.settingsHydrated;
      const outgoing =
        checkpointChanged && options?.persist !== false
          ? rememberOutgoingModel(state, state.params)
          : null;
      notePresetOnLoad(state, modelId, checkpointChanged);
      const previousWindow = rememberedWindow(modelId);
      noteLoadedContext(modelId, options?.maxTokensCap);
      const outgoingLimit = receivedTokenLimit?.checkpoint === state.params.checkpoint
        ? receivedTokenLimit.value
        : undefined;
      if (checkpointChanged && options?.trackQueuedSettings !== false) receivedTokenLimit = null;
      const deferred = checkpointChanged && options?.trackQueuedSettings !== false
        ? takeDeferredPreset(state, modelId)
        : undefined;
      const loadBase = checkpointChanged && options?.trackQueuedSettings !== false
        ? withSelectedPreset(state, state.params, (outgoing ?? state.paramsByModel)[modelId])
        : state.params;
      let baseParams = getReplayedParams(
        state.rememberParamsPerModel,
        rowsForQuant(state, outgoing ?? state.paramsByModel, modelId, ggufVariant ?? null),
        deferred ? { ...loadBase, ...deferred.values } : loadBase,
        modelId,
        checkpointChanged,
        options?.maxTokensCap ?? (checkpointChanged ? externalDisplayCap(modelId) ?? undefined : undefined),
      );
      const limit = !checkpointChanged ? liveReceivedLimit(state, options?.maxTokensCap) : undefined;
      // A same-model reload at a new context replays nothing, so Max must follow here.
      if (limit !== undefined) {
        baseParams = { ...baseParams, maxTokens: limit };
      } else if (
        !checkpointChanged &&
        options?.maxTokensCap !== undefined &&
        ((previousWindow !== null && state.params.maxTokens >= previousWindow) ||
          (state.rememberParamsPerModel &&
            state.paramsByModel[modelId]?.maxTokens ===
              REMEMBERED_MAX_TOKENS_MAX))
      ) {
        baseParams = { ...baseParams, maxTokens: options.maxTokensCap };
      }
      let nextMaxTokens = baseParams.maxTokens;
      if (checkpointChanged && isExternalModelId(modelId)) {
        const parsed = parseExternalModelId(modelId);
        const provider = parsed
          ? useExternalProvidersStore
              .getState()
              .providers.find((p) => p.id === parsed.providerId)
          : null;
        if (
          provider &&
          externalMaxTokensUnboundedAtMax(
            provider.providerType,
            parsed?.modelId,
            provider.maxOutputTokens,
          ) &&
          externalAtMax(state.params.checkpoint, state.params.maxTokens) &&
          (deferred?.values.maxTokens ??
            (state.rememberParamsPerModel && state.activePresetSource === "modified"
              ? state.receivedPreset?.maxTokens
              : undefined)) === undefined &&
          (outgoingLimit === undefined || outgoingLimit === REMEMBERED_MAX_TOKENS_MAX) &&
          !(state.rememberParamsPerModel && state.paramsByModel[modelId]?.maxTokens !== undefined)
        ) {
          nextMaxTokens = getExternalMaxOutputTokens(
            provider.providerType,
            parsed?.modelId,
            provider.maxOutputTokens,
            provider,
          );
        }
        // Unresolved provider or unread window: the 32,768 fallback would lower it for good.
        if (
          provider &&
          !externalServedWindowPending(
            provider.providerType,
            parsed?.modelId,
            provider.maxOutputTokens,
            provider,
          )
        ) {
          const cap = getExternalMaxOutputTokens(
            provider.providerType,
            parsed?.modelId,
            provider.maxOutputTokens,
            provider,
          );
          if (nextMaxTokens > cap) {
            nextMaxTokens = cap;
          }
        }
      }
      const nextGgufVariant = ggufVariant ?? null;
      const nextDeepResearchEnabled = isExternalModelId(modelId)
        ? !clampsDeepResearch &&
          state.permissionMode !== "full" &&
          !hasPinnedResearchConflict() &&
          !state.incognito &&
          pillPreference("deepResearchEnabled")
        : state.deepResearchEnabled;
      const queuedSettingsChanged = shouldAdvanceQueuedSettingsEpoch(
        {
          checkpoint: state.params.checkpoint,
          maxTokens: state.params.maxTokens,
          ggufVariant: state.activeGgufVariant,
          deepResearchEnabled: state.deepResearchEnabled,
        },
        {
          checkpoint: modelId,
          maxTokens: nextMaxTokens,
          ggufVariant: nextGgufVariant,
          deepResearchEnabled: nextDeepResearchEnabled,
        },
        options?.trackQueuedSettings !== false,
      );
      const nextParams = {
        ...baseParams,
        checkpoint: modelId,
        maxTokens: nextMaxTokens,
      };
      const restoredParams = checkpointChanged
        ? restoreThreadScopedParams(nextParams)
        : nextParams;
      // Kimi's limit ends with Kimi; an untracked change is a background load restoring the model.
      const ownThinking =
        checkpointChanged && options?.trackQueuedSettings !== false && !isKimiCheckpoint(modelId)
          ? thinkingUnderConstraint()
          : undefined;
      if (ownThinking !== undefined) constraintSuppressedThreadFields.delete("reasoningEnabled");
      return {
        params: restoredParams,
        ...(ownThinking === undefined ? {} : { reasoningEnabled: ownThinking }),
        ...deferred?.policy,
        failedModelLoad: null,
        loadingModelPick:
          checkpointChanged && state.loadingModelPick
            ? { ...state.loadingModelPick, selectionSuperseded: true }
            : state.loadingModelPick,
        ...getReplayStatePatch(state, nextParams, outgoing, baseParams),
        activeGgufVariant: nextGgufVariant,
        ...(isExternalModelId(modelId)
          ? {}
          : {
              supportsBuiltinWebSearch: false,
              supportsBuiltinCodeExecution: false,
              supportsBuiltinImageGeneration: false,
              supportsBuiltinWebFetch: false,
            }),
        ...(setsNewChatModel
          ? {
              newChatModel: {
                ...(newChatModelId === modelId
                  ? state.newChatModel
                  : {
                      ...NO_NEW_CHAT_MODEL,
                      loadId: isExternalModelId(modelId) ? null : state.activeLoadId,
                    }),
                modelId,
                ggufVariant: nextGgufVariant,
              },
            }
          : {}),
        ...(queuedSettingsChanged
          ? { queuedSettingsEpoch: state.queuedSettingsEpoch + 1 }
          : {}),
        ...(checkpointChanged
          ? {
              contextUsage: null,
              contextUsageByThreadId: {},
              activeModelIsLocal: false,
              specFallbackReason: null,
              mmprojFallbackReason: null,
              loadedVisionNeedsGpu: false,
              loadedPlacement: null,
              specDrafterKind: null,
            }
          : {}),
        deepResearchEnabled: nextDeepResearchEnabled,
      };
    });
    // No load or status follows an external pick, so schedule here, never with ownership.
    if (scheduleQwenMigration) {
      scheduleLegacyQwenDefaultsRetry(null);
    }
  },
  setActiveThreadId: (activeThreadId, options) =>
    set((state) => {
      const carryAutoCompact =
        options?.fromDraft &&
        activeThreadId !== null &&
        state.chatAutoCompactThreadId === state.activeThreadId &&
        state.chatAutoCompactPercent !== null;
      if (carryAutoCompact) {
        unsavedChatAutoCompact.set(activeThreadId, state.chatAutoCompactPercent);
      }
      if (activeThreadId !== state.activeThreadId) {
        if (activeThreadId !== null && !options?.fromDraft && activeThreadId !== draftEditsThreadId) {
          draftSamplingEdits.clear();
        }
        sentFromDraft = options?.fromDraft && activeThreadId ? { threadId: activeThreadId, typed: {} } : null;
        if (threadSettingsWriteThreadId !== null) flushThreadScopedSettingsWrite();
      }
      if (activeThreadId) chatFullAccessDecidedSinceOpen.delete(activeThreadId);
      const own = activeThreadId
        ? (state.contextUsageByThreadId[activeThreadId] ?? null)
        : null;
      return {
        ...chatFullAccessPermissionPatch(state, state.chatFullAccessGrants, activeThreadId),
        activeThreadId,
        ...(carryAutoCompact ? { chatAutoCompactThreadId: activeThreadId } : {}),
        ...(activeThreadId !== state.activeThreadId && !options?.draftMaterialized
          ? clearDraftChatSettings(state, activeThreadId === null)
          : {}),
        chatFullAccessPendingRunId: null,
        ...(activeThreadId || state.activeThreadId
          ? { draftMemoryOff: state.draftMemoryOff.filter(Boolean) }
          : {}),
        activeThreadEpoch: state.activeThreadEpoch + 1,
        contextUsage:
          own && own.modelId && own.modelId !== state.params.checkpoint ? null : own,
      };
    }),
  applyThreadScopedSettings: (threadId, settings, options) => {
    const savedFullAccess = (settings as { fullAccess?: unknown } | null | undefined)?.fullAccess;
    if (threadId !== null) {
      if (options?.temporary) temporaryChatSettings.set(threadId, settings ?? {});
      else temporaryChatSettings.delete(threadId);
    }
    if (threadId !== UNSENT_TEMPORARY_CHAT) {
      const saved =
        normalizeAutoCompactPercent(settings?.autoCompactPercent) ?? null;
      const current = get();
      const owner = current.chatAutoCompactThreadId;
      if (threadId === null && owner === current.activeThreadId) {
        // A null apply (pairing reset) keeps the active chat's own pick.
      } else {
        if (
          threadId !== null &&
          settledChatAutoCompact.has(threadId) &&
          (options?.fromRemote || saved === (unsavedChatAutoCompact.get(threadId) ?? null))
        ) {
          settledChatAutoCompact.delete(threadId);
          unsavedChatAutoCompact.delete(threadId);
        }
        const pending = threadId !== null && unsavedChatAutoCompact.has(threadId);
        const draft =
          threadId !== null &&
          !pending &&
          saved === null &&
          owner === null &&
          threadId === current.activeThreadId
            ? current.chatAutoCompactPercent
            : null;
        const value = pending
          ? (unsavedChatAutoCompact.get(threadId) ?? null)
          : (saved ?? draft);
        set({
          chatAutoCompactPercent: value,
          chatAutoCompactThreadId: threadId,
        });
        if (threadId !== null && ((pending && !settledChatAutoCompact.has(threadId)) || draft !== null)) {
          saveChatAutoCompactPercent(threadId, value);
        }
      }
    }
    set((state) => {
      settings = normalizeSavedThreadScopedSettings(settings);
      if (threadId !== null) retireFailedThreadFields(threadId);
      flushThreadScopedSettingsWrite();
      const heldFields = new Set<string>();
      const heldMarkers: ThreadScopedSettings = {};
      const opening = threadId === state.activeThreadId || threadId === UNSENT_TEMPORARY_CHAT;
      if (threadId !== null && threadScopedSettingsThreadId === null &&
          opening && state.codexFastMode && !settings?.codexFastMode) {
        heldFields.add("codexFastMode");
      }
      if (threadId !== null && threadScopedSettingsThreadId === null &&
          opening && hasPickedApps(state) && !settings?.mcpChatServerIds) {
        heldFields.add("mcpChatServerIds");
        heldFields.add("mcpEnabledForChat");
        if (state.deepResearchEnabled) heldMarkers.researchOverTools = true;
      }
      let heldEffort: ReasoningEffort | undefined;
      const heldPills: Partial<Record<ClampedPillKey, boolean>> = {};
      if (threadId !== null && threadId === pendingPairingThreadId) {
        holdDraftSamplingEdits(settings);
        for (const edit of heldThreadScopedEdits) {
          heldFields.add(edit.field);
          if (isThreadEditMarker(edit.field) && typeof edit.value === "boolean") {
            heldMarkers[edit.field] = edit.value;
          }
          if (edit.field === "reasoningEnabled" && typeof edit.value === "boolean") {
            heldMarkers.reasoningEnabled = edit.value;
          }
          if (edit.field === "reasoningEffort" && edit.value !== undefined) {
            heldEffort = edit.value as ReasoningEffort;
          }
          if (
            isClampedPillKey(edit.field) &&
            typeof edit.value === "boolean"
          ) {
            heldPills[edit.field] = edit.value;
          }
        }
        heldThreadScopedEdits = [];
        pendingPairingThreadId = null;
        pairingWindowDefaultsThreadId = null;
        closeThreadScopedPairingGate(threadId);
      } else if (
        threadId !== null ||
        pendingPairingThreadId === null ||
        pendingPairingThreadId !== state.activeThreadId
      ) {
        releaseHeldThreadScopedEdits();
      }
      const pending = pendingPairingThreadId !== null;
      if (threadScopedSettingsThreadId === null && threadId === null) {
        return state.threadScopedSettingsPending === pending
          ? state
          : { ...state, threadScopedSettingsPending: pending };
      }
      if (threadScopedSettingsThreadId === null) {
        // Capture the pre-window value: a held edit belongs to its chat, not the defaults.
        const captured = readInstallationDefaults(state) as Record<
          string,
          unknown
        >;
        const beforeWindow = (pairingWindowDefaults ??
          globalThreadScopedDefaults) as Record<string, unknown> | null;
        for (const field of heldFields) {
          if (hydratedDefaultsByHeldField.has(field)) {
            captured[field] = hydratedDefaultsByHeldField.get(field);
          } else if (beforeWindow && field in beforeWindow) {
            captured[field] = beforeWindow[field];
          } else if (field !== "mcpEnabledForChat" || !hasPickedApps(state)) {
            delete captured[field];
          }
          hydratedDefaultsByHeldField.delete(field);
        }
        // A live-effort pin must not become the default for snapshot-less chats.
        if (pinOwnsLiveReasoningEffort(state) && !heldFields.has("reasoningEffort")) {
          const onRecord = reasoningEffortOnRecord();
          if (onRecord === undefined) delete captured.reasoningEffort;
          else captured.reasoningEffort = onRecord;
        }
        globalThreadScopedDefaults = captured as ThreadScopedSettings;
      } else {
        globalThreadScopedDefaults = defaultsUnderOpenChat(state);
      }
      threadScopedSettingsThreadId = threadId;
      explicitlyEditedThreadFields.clear();
      for (const field of heldFields) explicitlyEditedThreadFields.add(field);
      constraintSuppressedThreadFields.clear();
      const stored = hasThreadScopedSettings(settings)
        ? (settings as ThreadScopedSettings)
        : null;
      activeThreadScopedSettings = hasKeys(heldMarkers) ? { ...stored, ...heldMarkers } : stored;
      let typed: ThreadScopedSettings = {};
      const before = chatsBegunDuringLoad.get(threadId ?? "");
      const begun = before?.resolved ?? newChatParams(before?.state, state.params.checkpoint);
      if (threadId !== null && stored === null) {
        const chat = before ?? {
          state: {
            params: { ...state.params, ...globalThreadScopedDefaults } as InferenceParams,
            paramsByModel: state.paramsByModel,
            rememberParamsPerModel: state.rememberParamsPerModel,
          },
          typed: typedForNewChat(state),
        };
        if (state.modelLoading) chatsBegunDuringLoad.set(threadId, chat);
        typed = { ...chat.typed, ...(sentFromDraft?.threadId === threadId ? sentFromDraft.typed : {}) };
        for (const key of Object.keys(typed)) explicitlyEditedThreadFields.add(key);
      }
      const begunDuringLoad = threadId !== null && !state.modelLoading && state.params.checkpoint && chatsBegunDuringLoad.delete(threadId);
      inheritsSystemPrompt = threadId !== null && stored?.systemPrompt === undefined &&
        !heldFields.has("systemPrompt");
      inheritsReasoningEffort = threadId !== null && stored?.reasoningEffort === undefined &&
        !heldFields.has("reasoningEffort");
      const nextState: Partial<ChatRuntimeStore> = {};
      const target = nextState as Record<string, unknown>;
      const applied: Record<string, unknown> = {};
      const paramsPatch: Record<string, unknown> = {};
      const { checkpoint } = state.params;
      const effortOfModel = !isExternalModelId(checkpoint)
        ? localReasoningEffort([checkpoint], state.reasoningEffortLevels, state.reasoningEffortDefault)
        : globalReasoningEffortSaved
          ? null
          : state.reasoningEffortDefault;
      // A saved chat without a Thinking choice, and no preference: the loaded model's own default.
      const thinkingOfModel =
        stored !== null && checkpoint && !isExternalModelId(checkpoint) && state.supportsReasoning &&
        loadOptionalBool(CHAT_REASONING_ENABLED_KEY) === null
          ? (pinnedReasoningEnabled(checkpoint) ?? reasoningDefaultOnLoad(checkpoint, true))
          : undefined;
      for (const key of THREAD_SCOPED_SETTING_KEYS) {
        if (heldFields.has(key)) {
          if (isClampedPillKey(key) && heldPills[key] !== undefined) {
            const value =
              state.modelLoading || isPillClampedOff(state, key)
                ? heldPills[key]
                : ownPill(state, key);
            applied[key] = value;
            activeThreadScopedSettings = {
              ...activeThreadScopedSettings,
              [key]: value,
            };
            const enabled = value && !isPillClampedOff(state, key);
            if (ownPill(state, key) !== enabled) {
              target[key] = enabled;
            }
          } else if (key === "reasoningEffort" && heldEffort !== undefined) {
            applied[key] = heldEffort;
            activeThreadScopedSettings = { ...activeThreadScopedSettings, reasoningEffort: heldEffort };
            if (pinOwnsLiveReasoningEffort(state)) effortDisplacedByPin = heldEffort;
            else nextState.reasoningEffort = heldEffort;
          } else if (key === "reasoningEnabled" && heldMarkers.reasoningEnabled !== undefined) {
            applied[key] = heldMarkers.reasoningEnabled;
            nextState.reasoningEnabled = heldMarkers.reasoningEnabled;
          } else {
            applied[key] = readThreadScopedValue(state, key);
          }
          continue;
        }
        if (key === "mcpChatServerIds") {
          // A chat saved with its own MCP switch but no list uses all enabled apps.
          const ids =
            stored?.mcpChatServerIds ??
            (stored?.mcpEnabledForChat === undefined ? defaultChatApps() : undefined);
          nextState.mcpChatServerIds = ids;
          if (ids) applied[key] = ids;
          continue;
        }
        // Full access was accepted via dialog; a switch must not drop it.
        if (key === "permissionMode" && state.permissionMode === "full") {
          const underneath =
            stored?.permissionMode ??
            globalThreadScopedDefaults?.permissionMode ??
            loadPermissionMode();
          if (underneath !== "full") {
            applied[key] = underneath;
            if (state.chatFullAccessPreviousMode !== null) nextState.chatFullAccessPreviousMode = underneath;
          }
          continue;
        }
        const value = typed[key] !== undefined
          ? typed[key]
          : stored?.[key] === undefined && begun[key] !== undefined
          ? begun[key]
          : key === "reasoningEffort" && stored?.[key] === undefined && effortOfModel
            ? effortOfModel
            : key === "reasoningEnabled" && stored?.[key] === undefined && thinkingOfModel !== undefined
            ? thinkingOfModel
            : firstSetThreadScopedValue(
                stored?.[key],
                npuPillDefault(checkpoint, key),
                globalThreadScopedDefaults?.[key],
              );
        if (value === undefined) continue;
        applied[key] = value;
        if (isClampedPillKey(key)) {
          const enabled = value === true && !isPillClampedOff(state, key);
          if (ownPill(state, key) !== enabled) {
            target[key] = enabled;
          }
          continue;
        }
        // A pinned effort stays on screen; the chat's level is recorded, not applied.
        if (key === "reasoningEffort" && pinOwnsLiveReasoningEffort(state)) {
          effortDisplacedByPin = value as ReasoningEffort;
          continue;
        }
        if (isSameThreadScopedValue(value, readThreadScopedValue(state, key))) {
          continue;
        }
        if (isThreadScopedParamKey(key)) {
          paramsPatch[key] = value;
        } else {
          target[key] = value;
        }
      }
      const pausedByResearch =
        (nextState.deepResearchEnabled ?? state.deepResearchEnabled) && chatPicksResearchOverTools();
      if (
        (nextState.deepResearchEnabled ?? state.deepResearchEnabled) &&
        (state.permissionMode === "full" ||
          // Create image is not a chat's own setting, so it is still on after a temporary chat.
          (threadId === null && !state.incognito && !state.deepResearchEnabled &&
            createImageHoldsResearch()) ||
          (!chatPicksResearchOverTools() &&
            MODEL_PILL_KEYS.some(
              (key) =>
                key !== "deepResearchEnabled" &&
                applied[key] === true &&
                (heldFields.has(key) || stored?.[key] === true),
            )))
      ) {
        nextState.deepResearchEnabled = false;
        applied.deepResearchEnabled = false;
      }
      if (threadId === null && state.activeThreadId === null && state.projectMcpServerIds) {
        Object.assign(nextState, projectAppsStart(state.projectMcpServerIds));
      }
      const researching = nextState.deepResearchEnabled ?? state.deepResearchEnabled;
      if (researching) applied.researchOverTools = true;
      if (hasKeys(paramsPatch)) {
        nextState.params = { ...state.params, ...paramsPatch };
      }
      // Kimi's enforcing effect doesn't rerun on thread switches, so enforce here.
      if (
        !researching &&
        isKimiCheckpoint(state.params.checkpoint) &&
        (target.toolsEnabled ?? ownPill(state, "toolsEnabled")) === true &&
        (applied.reasoningEnabled ?? state.reasoningEnabled) === true
      ) {
        if (pausedByResearch) {
          target.toolsEnabled = false;
        } else {
          applied.reasoningEnabled = false;
          if (threadId !== null) constraintSuppressedThreadFields.add("reasoningEnabled");
          if (state.reasoningEnabled || target.reasoningEnabled) target.reasoningEnabled = false;
        }
      }
      // Without a model or a preference, "on" is no choice to save with a new chat.
      if (stored === null && !state.params.checkpoint && !heldFields.has("reasoningEnabled") &&
          loadOptionalBool(CHAT_REASONING_ENABLED_KEY) === null) {
        delete applied.reasoningEnabled;
      }
      if (threadId !== null && (stored === null || heldFields.size > 0 || begunDuringLoad)) {
        scheduleThreadScopedSettingsWrite(
          threadId,
          stored === null
            ? withoutUnownedSampling(sanitizeThreadScopedSettings(applied))
            : null,
        );
      }
      if (!hasKeys(nextState)) {
        return state.threadScopedSettingsPending === pending
          ? state
          : { ...state, threadScopedSettingsPending: pending };
      }
      if (nextState.permissionMode !== undefined) {
        nextState.confirmToolCalls =
          nextState.permissionMode === "ask" ||
          nextState.permissionMode === "auto";
      }
      return {
        ...nextState,
        threadScopedSettingsPending: pending,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    });
    if (threadId !== null) restoreSavedChatFullAccess(threadId, savedFullAccess, options?.fromRemote);
    else applyRememberedModelPills(get());
  },
  setActiveProjectId: (activeProjectId) =>
    set((state) => {
      if (state.activeProjectId === activeProjectId) return { activeProjectId };
      draftAppsEdited = false;
      heldAppsDefault = null;
      const next = { activeProjectId, projectMcpServerIds: undefined };
      return state.activeThreadId === null && holdsProjectApps(state)
        ? { ...clearDraftChatSettings({ ...state, ...next }, true), ...next }
        : next;
    }),
  setProjectMcpServers: (projectId, ids, draftEpoch) => {
    set((state) => {
      if (state.activeProjectId !== projectId || JSON.stringify(ids) === JSON.stringify(state.projectMcpServerIds)) return state;
      const next = { projectMcpServerIds: ids };
      const picked = hasPickedApps(state) && !holdsProjectApps(state);
      if (draftEpoch !== state.mcpChatEpoch || picked) return next;
      if (!ids) {
        return state.activeThreadId === null && holdsProjectApps(state)
          ? { ...clearDraftChatSettings({ ...state, ...next }, true), ...next }
          : next;
      }
      const start = projectAppsStart(ids);
      captureThreadScopedEdit("mcpChatServerIds", null, start.mcpChatServerIds);
      if (draftAppsEdited) return { ...next, mcpChatServerIds: start.mcpChatServerIds };
      captureThreadScopedEdit("mcpEnabledForChat", null, start.mcpEnabledForChat);
      if (start.mcpEnabledForChat) captureThreadScopedEdit("deepResearchEnabled", null, false);
      return { ...next, ...start, queuedSettingsEpoch: state.queuedSettingsEpoch + 1 };
    });
    if (get().activeProjectId !== projectId) return;
    if (!ids) heldAppsDefault?.(researchSetSinceHeld);
    heldAppsDefault = null;
  },
  setDraftMemoryOff: (off, pairId = "") =>
    set((state) => ({
      draftMemoryOff: [
        ...state.draftMemoryOff.filter((id) => id !== pairId),
        ...(off ? [pairId] : []),
      ],
    })),
  setIncognito: (incognito) => {
    // Never saved: a launch into a temporary chat runs this before the server answers.
    set((state) => {
      if (incognito) return { incognito, deepResearchEnabled: false };
      const onDefaults =
        state.activeThreadId === null &&
        threadScopedSettingsThreadId === null &&
        pendingPairingThreadId === null;
      if (!state.incognito || !onDefaults) return { incognito };
      return { incognito, deepResearchEnabled: restoredDeepResearch({ ...state, incognito }) };
    });
  },
  giveUpDraft: () => set((state) => ({ draftEpoch: state.draftEpoch + 1 })),
  setSettingsPanelOpen: (settingsPanelOpen) => set({ settingsPanelOpen }),
  setEditingMessageId: (id) => set({ editingMessageId: id }),
  clearCheckpoint: (options) => {
    if (options?.persist !== false && isOnNewChatModel(get())) forgetNewChatModel();
    const restoredEffort = pinHoldsLiveEffort()
      ? takeEffortDisplacedByPin()
      : null;
    return set((state) => ({
      queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      ...(() => {
        const outgoing = rememberOutgoingModel(state, state.params);
        return outgoing ? { paramsByModel: outgoing } : {};
      })(),
      params: {
        ...state.params,
        checkpoint: "",
      },
      ...unloadedModelState(),
      ...(options?.preserveChatRuns ? {} : {
        contextUsageByThreadId: {},
        toolStatusByThreadId: {},
        toolLiveOutput: {},
        toolFullOutput: {},
        activeDiffusionCanvasByThreadId: {},
        liveGenerationByThreadId: {},
      }),
      reasoningEnabled: loadBool(CHAT_REASONING_ENABLED_KEY, true),
      reasoningEffort: restoredEffort ?? state.reasoningEffort,
      toolsEnabled: pillPreference("toolsEnabled"),
      codeToolsEnabled: pillPreference("codeToolsEnabled"),
      webFetchToolsEnabled: pillPreference("webFetchToolsEnabled"),
      deepResearchEnabled:
        state.permissionMode !== "full" && !state.incognito &&
        !hasPinnedResearchConflict() && pillPreference("deepResearchEnabled"),
    }));
  },
  setReasoningEnabled: (reasoningEnabled, options) =>
    set((state) => {
      if (options?.persist !== false) {
        saveBool(CHAT_REASONING_ENABLED_KEY, reasoningEnabled);
        if (
          state.params.checkpoint &&
          state.supportsReasoning &&
          !state.reasoningAlwaysOn &&
          state.supportsReasoningOff
        ) {
          persistReasoningEnabled(state.params.checkpoint, reasoningEnabled);
        }
      } else {
        noteConstraintSuppressedThreadField("reasoningEnabled");
      }
      return {
        reasoningEnabled,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setLastOpenRouterChosenModel: (lastOpenRouterChosenModel) =>
    set({ lastOpenRouterChosenModel }),
  setReasoningStyle: (reasoningStyle) =>
    set((state) => ({
      reasoningStyle,
      queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
    })),
  setRememberedParamsForModel: (modelId, patch) =>
    set((state) => {
      if (!modelId || !hasKeys(patch)) return state;
      const live = state.params.checkpoint === modelId;
      const autoMinP = patch.minPMode === "server-default" && patch.minP === undefined;
      const livePatch = autoMinP ? { ...patch, minP: live ? loadedMinP(state) : undefined } : patch;
      observeEditClock();
      notePickedForModel(modelId, livePatch);
      for (const key of Object.keys(livePatch)) {
        const barrier = { revision: editClock, nonce: 1 };
        acceptEdit(`model:${modelId}:${key}`, barrier);
        acceptEdit(`hold:${modelId}:${key}`, barrier);
      }
      if (patch.maxTokens !== undefined && receivedTokenLimit?.checkpoint === modelId) {
        receivedTokenLimit = null;
      }
      const merged = { ...state.paramsByModel[modelId], ...patch };
      if (autoMinP) {
        delete merged.minP;
        if (!state.settingsHydrated) forgetBeforeHydration(modelId, ["minP"]);
      }
      const next = { ...state.paramsByModel, [modelId]: merged };
      // The live recommendation belongs to the loaded quant, not the model.
      saveSettingsPatch({
        inferenceParamsByModel: { [modelId]: patch },
        ...(autoMinP && { forgetInferenceParamsByModel: { [modelId]: ["minP"] } }),
      });
      if (!state.settingsHydrated) {
        modelParamEditsBeforeHydration.set(modelId, {
          ...modelParamEditsBeforeHydration.get(modelId),
          ...patch,
        });
      }
      keepEditedSamplingFromForget(state, modelId, patch);
      const liveParams = live
        ? restoreThreadScopedParams(
            capParamsToLoadedContext(state, { ...state.params, ...livePatch }),
          )
        : null;
      const liveChanged =
        liveParams !== null &&
        shouldAdvanceQueuedSettingsEpoch(state.params, liveParams);
      if (liveChanged) getChangedInferenceParams(liveParams, state.params);
      return {
        paramsByModel: trackParamsByModel(state, next, modelId) ?? next,
        ...(liveChanged
          ? {
              params: liveParams,
              queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
            }
          : {}),
      };
    }),
  beginForgetRememberedSampling: (modelId) => {
    if (modelId) {
      samplingForgetsInFlight.set(
        modelId,
        new Set<string>(SAVED_SAMPLING_KEYS),
      );
    }
  },
  forgetRememberedSamplingForModel: (modelId, forgotten) =>
    set((state) => {
      if (!modelId) return state;
      const keys =
        samplingForgetsInFlight.get(modelId) ??
        new Set<string>(SAVED_SAMPLING_KEYS);
      samplingForgetsInFlight.delete(modelId);
      const row = state.paramsByModel[modelId];
      // A save omits server-picked Min P, so absence means server-default.
      const savedMinPMode = forgotten?.minP === undefined ? "server-default" : "custom";
      const minPMoved =
        (row?.minPMode !== undefined && row.minPMode !== savedMinPMode) ||
        (savedMinPMode === "custom" && row?.minP !== undefined && row.minP !== forgotten?.minP);
      for (const key of forgotten && row ? [...keys] : []) {
        const moved =
          key === "minP" || key === "minPMode"
            ? minPMoved
            : row[key as keyof PersistedInferenceParams] !== undefined &&
              forgotten?.[key] !== undefined &&
              row[key as keyof PersistedInferenceParams] !== forgotten[key];
        if (moved) keys.delete(key);
      }
      const chatOpen =
        settingsChatId() !== null && settingsChatId() === threadScopedSettingsThreadId;
      if (row && chatOpen && state.params.checkpoint === modelId) {
        for (const key of keys) {
          if (row[key as keyof PersistedInferenceParams] !== undefined) {
            captureThreadScopedEdit(key);
          }
        }
      }
      modelsWithForgottenSampling.add(modelId);
      if (!state.settingsHydrated) {
        modelSamplingForgetsBeforeHydration.set(modelId, keys);
        const edits = modelParamEditsBeforeHydration.get(modelId);
        if (edits) {
          for (const key of keys) {
            delete edits[key as keyof PersistedInferenceParams];
          }
        }
      }
      saveSettingsPatch({
        forgetInferenceParamsByModel: { [modelId]: [...keys] },
      });
      return {
        paramsByModel: withoutRememberedModelKeys(
          state.paramsByModel,
          modelId,
          keys,
        ),
      };
    }),
  returnForgottenSamplingToModel: async (modelId, forgotten, recommendFor) => {
    if (
      pendingPairingThreadId !== null &&
      !(await awaitThreadScopedPairing(pendingPairingThreadId))
    ) {
      return;
    }
    const state = get();
    if (
      pendingPairingThreadId !== null ||
      state.params.checkpoint !== modelId ||
      state.activePresetSource === "custom" ||
      (state.activePresetSource === "modified" &&
        getPresetSource(state.activePreset) === "custom")
    ) {
      return;
    }
    const newChat = threadScopedSettingsThreadId === null;
    const recommended = recommendFor(
      newChat
        ? state.reasoningEnabled
        : (globalThreadScopedDefaults?.reasoningEnabled ?? state.reasoningEnabled),
    );
    const shown = (newChat ? state.params : globalThreadScopedDefaults) as Record<
      string,
      unknown
    > | null;
    if (!shown) return;
    const stale = Object.entries(recommended).filter(
      ([key]) => forgotten[key] !== undefined && shown[key] === forgotten[key],
    );
    if (stale.length === 0) return;
    const returned = Object.fromEntries(
      stale.filter(([key, value]) => shown[key] !== value),
    ) as PersistedInferenceParams;
    if (hasKeys(returned)) {
      // Not an edit: model memory would pin this recommendation over later ones.
      if (newChat) state.setParams({ ...state.params, ...returned }, { persist: false });
      saveSettingsPatch({ inferenceParams: returned });
      noteThreadScopedDefaults(returned);
    }
    if (newChat) get().releasePresetEditedKeys(stale.map(([key]) => key));
  },
  setReasoningEffort: (reasoningEffort) => {
    const checkpoint = useChatRuntimeStore.getState().params.checkpoint;
    const { effortByModel, setModelReasoningEffort } =
      useModelReasoningEffortStore.getState();
    const pinned = checkpoint ? effortByModel[checkpoint] : undefined;
    if (checkpoint && pinned !== undefined && pinned !== reasoningEffort) {
      setModelReasoningEffort(checkpoint, null);
    }
    if (checkpoint && !isExternalModelId(checkpoint)) {
      persistLocalReasoningEffort(checkpoint, reasoningEffort);
    }
    set((state) => {
      if (pinned !== reasoningEffort) effortDisplacedByPin = null;
      setScalarSettingVersion(
        "reasoningEffort",
        reasoningEffort,
        state.reasoningEffort,
      );
      return {
        reasoningEffort,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    });
  },
  setPreserveThinking: (preserveThinking) =>
    set((state) => {
      setScalarSettingVersion(
        "preserveThinking",
        preserveThinking,
        // The live value can be the model's default, which nobody chose yet.
        storedPreserveThinking ?? !preserveThinking,
      );
      notePreserveThinkingPreference(preserveThinking);
      return {
        preserveThinking,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setToolsEnabled: (toolsEnabled, options) =>
    set((state) => {
      if (options?.persist !== false) {
        saveBool(CHAT_TOOLS_ENABLED_KEY, toolsEnabled);
      } else {
        noteConstraintSuppressedThreadField("toolsEnabled");
      }
      if (toolsEnabled) saveBool(CHAT_DEEP_RESEARCH_ENABLED_KEY, false);
      return pillChange(state, "toolsEnabled", toolsEnabled);
    }),
  setKeepModelsLoaded: (keepModelsLoaded) => set({ keepModelsLoaded }),
  setLocalMediaModelsReady: ({ image, video }) =>
    set((state) =>
      state.localImageModelReady === image && state.localVideoModelReady === video
        ? state
        : { localImageModelReady: image, localVideoModelReady: video },
    ),
  setCodeToolsEnabled: (codeToolsEnabled) =>
    set((state) => {
      saveBool(CHAT_CODE_TOOLS_ENABLED_KEY, codeToolsEnabled);
      if (codeToolsEnabled) saveBool(CHAT_DEEP_RESEARCH_ENABLED_KEY, false);
      return pillChange(state, "codeToolsEnabled", codeToolsEnabled);
    }),
  setDeepResearchEnabled: (deepResearchEnabled, options) =>
    set((state) => {
      if (
        deepResearchEnabled &&
        isPillClampedOff(state, "deepResearchEnabled")
      ) {
        return state;
      }
      if (options?.remember !== false) draftAppsEdited = researchSetSinceHeld = true;
      (options?.remember === false ? saveSideEffectBool : saveBool)(
        CHAT_DEEP_RESEARCH_ENABLED_KEY,
        deepResearchEnabled,
      );
      if (deepResearchEnabled) captureThreadScopedEdit("researchOverTools", null, true);
      return pillChange(state, "deepResearchEnabled", deepResearchEnabled);
    }),
  setResearchWebsitePolicy: (researchWebsitePolicy) =>
    set((state) => {
      saveResearchWebsitePolicy(researchWebsitePolicy);
      return {
        researchWebsitePolicy,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setResearchModelTimeoutSeconds: (researchModelTimeoutSeconds) =>
    set((state) => {
      const seconds = isSupportedResearchModelTimeout(
        researchModelTimeoutSeconds,
      )
        ? researchModelTimeoutSeconds
        : DEFAULT_RESEARCH_MODEL_TIMEOUT_SECONDS;
      persistSetting(CHAT_DEEP_RESEARCH_MODEL_TIMEOUT_KEY, String(seconds));
      return {
        researchModelTimeoutSeconds: seconds,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setResearchMcpSources: (researchMcpSources) =>
    set((state) => {
      const sources = normalizeResearchMcpSources(researchMcpSources);
      persistSetting(
        CHAT_DEEP_RESEARCH_MCP_SOURCES_KEY,
        JSON.stringify(sources),
      );
      return {
        researchMcpSources: sources,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setCollapseHtmlArtifacts: (collapseHtmlArtifacts) =>
    set(() => {
      saveBool(CHAT_COLLAPSE_HTML_ARTIFACTS_KEY, collapseHtmlArtifacts);
      return { collapseHtmlArtifacts };
    }),
  setAllowArtifactNetworkAccess: (allowArtifactNetworkAccess) =>
    set(() => {
      saveBool(
        CHAT_ALLOW_ARTIFACT_NETWORK_ACCESS_KEY,
        allowArtifactNetworkAccess,
      );
      return { allowArtifactNetworkAccess };
    }),
  setSearchImages: (searchImages) =>
    set(() => {
      saveBool(CHAT_SEARCH_IMAGES_KEY, searchImages);
      return { searchImages };
    }),
  includeMcpServer: (id) => {
    const state = get();
    if (state.mcpEnabledForChat && !state.mcpChatServerIds) return true;
    const ids = state.mcpEnabledForChat ? state.mcpChatServerIds ?? [] : [];
    if (ids.includes(id)) return true;
    if (ids.length >= MAX_CHAT_MCP_SERVERS) {
      toast.warning(`Uncheck an app first. A chat can select up to ${MAX_CHAT_MCP_SERVERS} apps.`);
      return false;
    }
    state.selectMcpServers([...ids, id]);
    return true;
  },
  selectMcpServers: (requested) => {
    const ids = boundedMcpServerIds(requested);
    if (requested.length > ids.length && ids.length === MAX_CHAT_MCP_SERVERS) {
      toast.warning(`Only the first ${MAX_CHAT_MCP_SERVERS} apps are selected. Uncheck an app to add another.`);
    }
    const enabled = ids.length > 0;
    if (enabled && !get().mcpEnabledForChat) saveCapPickedWithMcp(false);
    captureThreadScopedEdit("mcpChatServerIds", null, ids);
    captureThreadScopedEdit("mcpEnabledForChat", null, enabled);
    if (enabled) captureThreadScopedEdit("deepResearchEnabled", null, false);
    saveDefaultChatApps(enabled, ids);
    set((state) => ({
      ...changedPills("mcpEnabledForChat", enabled),
      queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      mcpChatServerIds: ids,
    }));
  },
  setMcpEnabledForChat: (mcpEnabledForChat) =>
    set((state) => {
      draftAppsEdited = true;
      captureThreadScopedEdit("mcpEnabledForChat", null, mcpEnabledForChat);
      if (mcpEnabledForChat) captureThreadScopedEdit("deepResearchEnabled", null, false);
      // While settings load, a missing list may only mean the saved one isn't here yet.
      const ids = state.mcpChatServerIds ?? (state.settingsHydrated ? [] : undefined);
      saveDefaultChatApps(mcpEnabledForChat, mcpEnabledForChat ? ids : undefined);
      if (mcpEnabledForChat && !state.mcpEnabledForChat) {
        saveCapPickedWithMcp(false);
      }
      return pillChange(state, "mcpEnabledForChat", mcpEnabledForChat);
    }),
  setConfirmToolCalls: (confirmToolCalls) =>
    set((state) => {
      saveBool(CHAT_CONFIRM_TOOL_CALLS_KEY, confirmToolCalls);
      if (state.permissionMode === "full") {
        return {
          confirmToolCalls,
          chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + 1,
          queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
        };
      }
      const permissionMode: PermissionMode = confirmToolCalls ? "ask" : "off";
      savePermissionMode(permissionMode);
      return {
        confirmToolCalls,
        permissionMode,
        ...(confirmToolCalls && {
          alwaysAllowToolsBySession: withoutAlwaysAllowed(state),
          chatFullAccessGrants: revokeFullAccessForPick(state),
        }),
        chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + 1,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setSandboxLevel: (sandboxLevel) =>
    set((state) => {
      saveString(CHAT_SANDBOX_LEVEL_KEY, sandboxLevel);
      return { sandboxLevel, queuedSettingsEpoch: state.queuedSettingsEpoch + 1 };
    }),
  setPermissionMode: (permissionMode) =>
    set((state) => {
      savePermissionMode(permissionMode);
      if (permissionMode === "full") {
        saveSideEffectBool(CHAT_DEEP_RESEARCH_ENABLED_KEY, false);
        return {
          permissionMode,
          chatFullAccessPreviousMode: null,
          bypassPermissions: true,
          confirmToolCalls: false,
          deepResearchEnabled: false,
          codeToolsDeclinedUnderFullAccess: codeDeclinedOnEnteringFullAccess(state),
          chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + 1,
          queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
        };
      }
      const confirmToolCalls =
        permissionMode === "ask" || permissionMode === "auto";
      saveBool(CHAT_CONFIRM_TOOL_CALLS_KEY, confirmToolCalls);
      return {
        permissionMode,
        ...(permissionMode === "ask" && { alwaysAllowToolsBySession: withoutAlwaysAllowed(state) }),
        chatFullAccessPreviousMode: null,
        chatFullAccessPendingRunId: null,
        chatFullAccessGrants: revokeFullAccessForPick(state),
        bypassPermissions: false,
        confirmToolCalls,
        codeToolsDeclinedUnderFullAccess: false,
        chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + 1,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setDefaultPermissionMode: (permissionMode) => {
    // Saved first: Settings reads the default back when the store notifies.
    if (permissionMode === "full") {
      get().setPermissionMode(permissionMode);
      return;
    }
    ownUnsentTemporaryChat();
    rememberFullAccess(false);
    persistGlobalSetting(CHAT_PERMISSION_MODE_KEY, permissionMode);
    persistGlobalSetting(
      CHAT_CONFIRM_TOOL_CALLS_KEY,
      String(permissionMode === "ask" || permissionMode === "auto"),
    );
    if (globalThreadScopedDefaults !== null) {
      globalThreadScopedDefaults = { ...globalThreadScopedDefaults, permissionMode };
    }
    if (pairingWindowDefaults !== null) {
      pairingWindowDefaults = { ...pairingWindowDefaults, permissionMode };
    }
    if (isHeldThreadScopedField("permissionMode")) {
      hydratedDefaultsByHeldField.set("permissionMode", permissionMode);
    }
    if (permissionMode === "ask") {
      set({ alwaysAllowToolsBySession: forgetAlwaysAllowed(get().alwaysAllowToolsBySession) });
    }
    get().setPermissionMode(permissionMode);
  },
  setBypassPermissions: (bypassPermissions) =>
    set((state) => {
      rememberFullAccess(bypassPermissions);
      if (bypassPermissions) {
        saveSideEffectBool(CHAT_DEEP_RESEARCH_ENABLED_KEY, false);
        return {
          bypassPermissions,
          permissionMode: "full" as PermissionMode,
          chatFullAccessPreviousMode: null,
          confirmToolCalls: false,
          deepResearchEnabled: false,
          codeToolsDeclinedUnderFullAccess: codeDeclinedOnEnteringFullAccess(state),
          chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + 1,
          queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
        };
      }
      const permissionMode =
        threadScopedOverride("permissionMode") ?? loadPermissionMode();
      return {
        bypassPermissions,
        permissionMode,
        chatFullAccessPreviousMode: null,
        chatFullAccessPendingRunId: null,
        chatFullAccessGrants: revokeFullAccessForPick(state),
        confirmToolCalls: permissionMode === "ask" || permissionMode === "auto",
        codeToolsDeclinedUnderFullAccess: false,
        chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + 1,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  grantChatFullAccess: (grant) => {
    set((state) => {
      if (!grant.runId || !grant.sessionId) return state;
      grant = {
        ...grant,
        threadId: grant.threadId || state.chatFullAccessThreadByRunId[grant.runId] || "",
        choiceVersion: state.chatPermissionChoiceVersion,
      };
      const grants = { ...state.chatFullAccessGrants, [grant.runId]: grant };
      return {
        chatFullAccessGrants: grants,
        chatFullAccessPendingRunId: !grant.threadId && state.activeThreadId === null
          ? grant.runId : state.chatFullAccessPendingRunId,
        ...chatFullAccessPermissionPatch(state, grants, state.activeThreadId),
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    });
    saveGrantedChats(get().chatFullAccessGrants);
  },
  adoptChatFullAccessRun: (runId, threadId) => {
    set((state) => {
      if (!runId || !threadId || threadId === "__default") return state;
      const grant = state.chatFullAccessGrants[runId];
      const recorded = state.chatFullAccessThreadByRunId[runId];
      if (recorded && recorded !== threadId) return state;
      const runThreads = recorded
        ? state.chatFullAccessThreadByRunId
        : { ...state.chatFullAccessThreadByRunId, [runId]: threadId };
      if (!grant || grant.threadId) return recorded ? state : { chatFullAccessThreadByRunId: runThreads };
      const grants = { ...state.chatFullAccessGrants };
      if (grant.choiceVersion === state.chatPermissionChoiceVersion) grants[runId] = { ...grant, threadId };
      else delete grants[runId];
      return {
        chatFullAccessGrants: grants,
        chatFullAccessThreadByRunId: runThreads,
        chatFullAccessPendingRunId: state.chatFullAccessPendingRunId === runId ? null : state.chatFullAccessPendingRunId,
        ...chatFullAccessPermissionPatch(state, grants, state.activeThreadId),
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    });
    saveGrantedChats(get().chatFullAccessGrants);
  },
  clearUnadoptedChatFullAccessRun: (runId) =>
    set((state) => {
      // Keep the run's thread mapping: a late first-turn upgrade ack binds through it.
      const grant = state.chatFullAccessGrants[runId];
      if (!grant || grant.threadId) return state;
      const grants = { ...state.chatFullAccessGrants };
      delete grants[runId];
      return {
        chatFullAccessGrants: grants,
        chatFullAccessPendingRunId: state.chatFullAccessPendingRunId === runId
          ? null : state.chatFullAccessPendingRunId,
      };
    }),
  clearChatFullAccessGrants: () =>
    set((state) => {
      const permissions = withChatFullAccess(state, {}, state.activeThreadId);
      return {
        chatFullAccessGrants: {},
        chatFullAccessPendingRunId: null,
        chatFullAccessThreadByRunId: {},
        permissionMode: permissions.permissionMode,
        bypassPermissions: permissions.bypassPermissions,
        confirmToolCalls: permissions.confirmToolCalls,
        chatFullAccessPreviousMode: null,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setBypassConfirmOpen: (bypassConfirmOpen) =>
    set(() => ({ bypassConfirmOpen })),
  allowToolAlways: (sessionId, toolName, connection = "") =>
    set((state) => {
      const current = state.alwaysAllowToolsBySession.get(sessionId);
      if (current?.get(toolName) === connection) return state;
      const next = new Map(state.alwaysAllowToolsBySession);
      next.set(sessionId, new Map(current ?? []).set(toolName, connection));
      rememberTool(sessionId, toolName, connection, temporaryChatSettings, next);
      return { alwaysAllowToolsBySession: next };
    }),
  forgetToolsAllowed: (toolPrefix) =>
    set((state) => ({
      alwaysAllowToolsBySession: new Map(
        [...state.alwaysAllowToolsBySession].map(([session, tools]) => [
          session,
          new Map([...tools].filter(([tool]) => !tool.startsWith(toolPrefix))),
        ]),
      ),
    })),
  setToolConfirmation: (
    toolCallId,
    approvalId,
    sessionId,
    autoAllowKey,
    threadId,
    imageDisclosure,
    runId,
    computerUse,
    toolName,
    sandboxPaths,
    mcpConnection,
    quoted,
    paidPicture,
  ) =>
    set((state) => ({
      toolConfirmations: {
        ...state.toolConfirmations,
        [toolCallId]: {
          approvalId,
          sessionId,
          autoAllowKey,
          threadId,
          imageDisclosure,
          runId,
          computerUse,
          toolName,
          sandboxPaths,
          mcpConnection,
          quoted,
          paidPicture,
        },
      },
    })),
  clearToolConfirmation: (toolCallId) =>
    set((state) => {
      if (
        !Object.prototype.hasOwnProperty.call(
          state.toolConfirmations,
          toolCallId,
        )
      ) {
        return state;
      }
      const next = { ...state.toolConfirmations };
      delete next[toolCallId];
      return { toolConfirmations: next };
    }),
  setToolNetworkRequest: (toolCallId, request, requestId) =>
    set((state) => {
      const shown = state.toolNetworkRequests[toolCallId];
      if (request === null) {
        if (!shown || (requestId !== undefined && shown.id !== requestId)) return state;
        const next = { ...state.toolNetworkRequests };
        delete next[toolCallId];
        return { toolNetworkRequests: next };
      }
      return { toolNetworkRequests: { ...state.toolNetworkRequests, [toolCallId]: request } };
    }),
  setWebFetchToolsEnabled: (webFetchToolsEnabled) =>
    set((state) => {
      saveBool(CHAT_WEB_FETCH_TOOLS_ENABLED_KEY, webFetchToolsEnabled);
      return pillChange(state, "webFetchToolsEnabled", webFetchToolsEnabled);
    }),
  setRagEnabled: (ragEnabled) =>
    set((state) => {
      if (ragEnabled !== state.ragEnabled) captureThreadScopedEdit("ragEnabled");
      return {
        ragEnabled,
        ragPanelHidden: false,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setRagPanelHidden: (ragPanelHidden) => set({ ragPanelHidden }),
  setRagPanelFileCount: (ragPanelFileCount) => set({ ragPanelFileCount }),
  setProjectAttachmentTarget: (projectAttachmentTarget) =>
    set(() => {
      saveString(CHAT_PROJECT_ATTACHMENT_TARGET_KEY, projectAttachmentTarget);
      return { projectAttachmentTarget };
    }),
  setThreadProjectAttachmentTarget: (threadId, target) =>
    set((state) => {
      if (threadId === null) {
        pendingAttachmentTargetClaim += 1;
      }
      return {
        projectAttachmentTargetByThread: {
          ...state.projectAttachmentTargetByThread,
          [threadId ?? PENDING_CHAT_ATTACHMENT_KEY]: target,
        },
      };
    }),
  adoptPendingProjectAttachmentTarget: (threadId, claim) =>
    set((state) => {
      if (claim !== undefined && claim !== pendingAttachmentTargetClaim) {
        return state;
      }
      const pending =
        state.projectAttachmentTargetByThread[PENDING_CHAT_ATTACHMENT_KEY];
      if (
        pending === undefined ||
        threadId in state.projectAttachmentTargetByThread
      ) {
        return state;
      }
      const next = { ...state.projectAttachmentTargetByThread };
      delete next[PENDING_CHAT_ATTACHMENT_KEY];
      next[threadId] = pending;
      return { projectAttachmentTargetByThread: next };
    }),
  clearPendingProjectAttachmentTarget: () =>
    set((state) => {
      const byThread = state.projectAttachmentTargetByThread;
      if (!(PENDING_CHAT_ATTACHMENT_KEY in byThread)) {
        return state;
      }
      pendingAttachmentTargetClaim += 1;
      const next = { ...byThread };
      delete next[PENDING_CHAT_ATTACHMENT_KEY];
      return { projectAttachmentTargetByThread: next };
    }),
  setRememberParamsPerModel: (rememberParamsPerModel) =>
    set((state) => {
      setScalarSettingVersion(
        "rememberParamsPerModel",
        rememberParamsPerModel,
        state.rememberParamsPerModel,
      );
      const snapshot = pickRememberedParams(
        withoutActiveThreadParams(state, state.params),
      );
      const remembered = recordMaxTokensAsMax(
        snapshot,
        rememberedWindow(state.params.checkpoint),
        state.paramsByModel[state.params.checkpoint]?.maxTokens,
      );
      const paramsByModel = trackParamsByModel(
        state,
        getRememberedParamsPatch(
          rememberParamsPerModel,
          state.paramsByModel,
          state.params.checkpoint,
          remembered,
          remembered,
        ),
        state.params.checkpoint,
      );
      if (paramsByModel && state.settingsHydrated && state.params.checkpoint) {
        saveSettingsPatch({
          inferenceParamsByModel: {
            [state.params.checkpoint]: paramsByModel[state.params.checkpoint],
          },
        });
      }
      // The global set may still be the last model's, so write it.
      if (!rememberParamsPerModel && state.settingsHydrated) {
        saveSettingsPatch({ inferenceParams: snapshot });
        noteThreadScopedDefaults(snapshot);
      }
      return {
        rememberParamsPerModel,
        ...(paramsByModel ? { paramsByModel } : {}),
      };
    }),
  setRagSource: (ragSource) =>
    set((state) => {
      saveRagSource(ragSource);
      return {
        ragSource,
        ragPanelHidden: false,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setRagMode: (ragMode) =>
    set((state) => {
      saveString(CHAT_RAG_MODE_KEY, ragMode);
      return {
        ragMode,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setRagTopK: (ragTopK) =>
    set((state) => {
      saveString(CHAT_RAG_TOP_K_KEY, String(ragTopK));
      return {
        ragTopK,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setRagAutoInject: (ragAutoInject) =>
    set((state) => {
      saveString(CHAT_RAG_AUTOINJECT_KEY, ragAutoInject);
      return {
        ragAutoInject,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setRagAutoInjectMinScore: (ragAutoInjectMinScore) =>
    set((state) => {
      saveString(
        CHAT_RAG_AUTOINJECT_MIN_SCORE_KEY,
        String(ragAutoInjectMinScore),
      );
      return {
        ragAutoInjectMinScore,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setRagOcrScanned: (ragOcrScanned) =>
    set(() => {
      saveBool(CHAT_RAG_OCR_KEY, ragOcrScanned);
      return { ragOcrScanned };
    }),
  setRagCaptionFigures: (ragCaptionFigures) =>
    set(() => {
      saveBool(CHAT_RAG_CAPTION_KEY, ragCaptionFigures);
      return { ragCaptionFigures };
    }),
  setToolStatus: (threadId, status, owner) =>
    set((state) => {
      const next = { ...state.toolStatusByThreadId };
      const entries = state.toolStatusByThreadId[threadId] ?? [];
      const mine = entries.find((e) => e.owner === owner);
      if (!status) {
        if (mine === undefined) return state;
        const rest = entries.filter((e) => e !== mine);
        if (rest.length > 0) {
          next[threadId] = rest;
        } else {
          delete next[threadId];
        }
      } else {
        if (mine?.status === status) return state;
        const entry = { status, startedAt: Date.now(), owner };
        next[threadId] = mine
          ? entries.map((e) => (e === mine ? entry : e))
          : [...entries, entry];
      }
      return { toolStatusByThreadId: next };
    }),
  appendToolLiveOutput: (toolCallId, text) =>
    set((state) => ({
      toolLiveOutput: {
        ...state.toolLiveOutput,
        [toolCallId]: (state.toolLiveOutput[toolCallId] ?? "") + text,
      },
    })),
  setToolFullOutput: (toolCallId, text) =>
    set((state) => ({
      toolFullOutput: {
        ...state.toolFullOutput,
        [toolCallId]: text,
      },
    })),
  clearToolFullOutput: (toolCallId) =>
    set((state) => {
      if (!(toolCallId in state.toolFullOutput)) {
        return {};
      }
      const next = { ...state.toolFullOutput };
      delete next[toolCallId];
      return { toolFullOutput: next };
    }),
  clearToolLiveOutput: (toolCallId) =>
    set((state) => {
      if (toolCallId === undefined) {
        return Object.keys(state.toolLiveOutput).length
          ? { toolLiveOutput: {} }
          : {};
      }
      if (!(toolCallId in state.toolLiveOutput)) {
        return {};
      }
      const next = { ...state.toolLiveOutput };
      delete next[toolCallId];
      return { toolLiveOutput: next };
    }),
  setActiveDiffusionCanvas: (threadId, canvas) =>
    set((state) => ({
      activeDiffusionCanvasByThreadId: {
        ...state.activeDiffusionCanvasByThreadId,
        [threadId || "__default"]: canvas,
      },
    })),
  clearActiveDiffusionCanvasForThread: (threadId) =>
    set((state) => {
      const key = threadId || "__default";
      if (state.activeDiffusionCanvasByThreadId[key] === undefined) return state;
      const next = { ...state.activeDiffusionCanvasByThreadId };
      delete next[key];
      return { activeDiffusionCanvasByThreadId: next };
    }),
  setLivePrefill: (threadId, prefill) =>
    set((state) => {
      const key = threadId || "__default";
      const previous = state.liveGenerationByThreadId[key];
      prefill = withPrefillFit(previous, prefill);
      const prefillShown = prefillLabelShown(previous, prefill);
      return {
        liveGenerationByThreadId: {
          ...state.liveGenerationByThreadId,
          [key]: { prefill, prefillShown, decode: null },
        },
      };
    }),
  setLiveDecode: (threadId, decode) =>
    set((state) => {
      const key = threadId || "__default";
      const current = state.liveGenerationByThreadId[key];
      return {
        liveGenerationByThreadId: {
          ...state.liveGenerationByThreadId,
          [key]: {
            prefill: current?.prefill ?? null,
            prefillShown: current?.prefillShown ?? false,
            decode,
            ...(current?.settled ? { settled: true } : {}),
          },
        },
      };
    }),
  setLiveCompacting: (threadId, compacting) =>
    set((state) => {
      const key = threadId || "__default";
      const current = state.liveGenerationByThreadId[key];
      if (!compacting && !current?.compacting) return state;
      const next: LiveGenerationProgress = compacting
        ? { prefill: null, prefillShown: false, decode: null, compacting: true }
        : { ...current!, compacting: false };
      return {
        liveGenerationByThreadId: { ...state.liveGenerationByThreadId, [key]: next },
      };
    }),
  setLiveStarting: (threadId, starting) =>
    set((state) => {
      const key = threadId || "__default";
      const current = state.liveGenerationByThreadId[key];
      if (!starting && !current?.starting) return state;
      const next: LiveGenerationProgress = {
        prefill: current?.prefill ?? null,
        prefillShown: current?.prefillShown ?? false,
        decode: current?.decode ?? null,
        ...(current?.compacting ? { compacting: true } : {}),
        ...(current?.settled ? { settled: true } : {}),
        starting,
      };
      return {
        liveGenerationByThreadId: { ...state.liveGenerationByThreadId, [key]: next },
      };
    }),
  settleLiveGeneration: (threadId) =>
    set((state) => {
      const key = threadId || "__default";
      const current = state.liveGenerationByThreadId[key];
      if (current === undefined || current.settled) return state;
      return {
        liveGenerationByThreadId: { ...state.liveGenerationByThreadId, [key]: { ...current, settled: true } },
      };
    }),
  clearLiveGenerationForThread: (threadId) =>
    set((state) => {
      const key = threadId || "__default";
      if (state.liveGenerationByThreadId[key] === undefined) return state;
      const next = { ...state.liveGenerationByThreadId };
      delete next[key];
      return { liveGenerationByThreadId: next };
    }),
  setGeneratingStatus: (generatingStatus) => set({ generatingStatus }),
  setAutoHealToolCalls: (autoHealToolCalls) =>
    set((state) => {
      setScalarSettingVersion(
        "autoHealToolCalls",
        autoHealToolCalls,
        state.autoHealToolCalls,
      );
      return {
        autoHealToolCalls,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setNudgeToolCalls: (nudgeToolCalls) =>
    set((state) => {
      setScalarSettingVersion(
        "nudgeToolCalls",
        nudgeToolCalls,
        state.nudgeToolCalls,
      );
      return {
        nudgeToolCalls,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setDeduplicateToolCalls: (deduplicateToolCalls) =>
    set((state) => {
      setScalarSettingVersion(
        "deduplicateToolCalls",
        deduplicateToolCalls,
        state.deduplicateToolCalls,
      );
      return {
        deduplicateToolCalls,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setAutoCompactEnabled: (autoCompactEnabled) =>
    set((state) => {
      setScalarSettingVersion(
        "autoCompactEnabled",
        autoCompactEnabled,
        state.autoCompactEnabled,
      );
      return {
        autoCompactEnabled,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setAutoCompactPercent: (autoCompactPercent) =>
    set((state) => {
      setScalarSettingVersion(
        "autoCompactPercent",
        autoCompactPercent,
        state.autoCompactPercent,
      );
      return {
        autoCompactPercent,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setModelAutoCompactPercent: (model, percent) =>
    set((state) => {
      const autoCompactPercentByModel = {
        ...state.autoCompactPercentByModel,
        [model]: percent,
      };
      setScalarSettingVersion(
        "autoCompactPercentByModel",
        autoCompactPercentByModel,
        state.autoCompactPercentByModel,
      );
      return { autoCompactPercentByModel };
    }),
  setChatAutoCompactPercent: (percent, options) => {
    const threadId = get().activeThreadId;
    // No queuedSettingsEpoch bump: it would remount the context card per tick.
    set({ chatAutoCompactPercent: percent, chatAutoCompactThreadId: threadId });
    if (threadId && options?.persist !== false) {
      saveChatAutoCompactPercent(threadId, percent);
    }
  },
  setKeepRunningWhenTabClosed: (keepRunningWhenTabClosed) =>
    set((state) => {
      setScalarSettingVersion(
        "keepRunningWhenTabClosed",
        keepRunningWhenTabClosed,
        state.keepRunningWhenTabClosed,
      );
      return {
        keepRunningWhenTabClosed,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setMaxToolCallsPerMessage: (maxToolCallsPerMessage) =>
    set((state) => {
      saveCapBeforeMcp(null);
      saveCapPickedWithMcp(state.mcpEnabledForChat);
      automaticMcpCaps.delete(pendingPatch);
      setScalarSettingVersion(
        "maxToolCallsPerMessage",
        maxToolCallsPerMessage,
        state.maxToolCallsPerMessage,
      );
      return {
        maxToolCallsPerMessage,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setToolCallTimeout: (toolCallTimeout) =>
    set((state) => {
      setScalarSettingVersion(
        "toolCallTimeout",
        toolCallTimeout,
        state.toolCallTimeout,
      );
      return {
        toolCallTimeout,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      };
    }),
  setGpuMemoryMode: (gpuMemoryMode) => set({ gpuMemoryMode }),
  setGpuLayers: (gpuLayers) => set({ gpuLayers }),
  setNCpuMoe: (nCpuMoe) => set({ nCpuMoe }),
  setSplitRatio: (splitRatio) => set({ splitRatio }),
  setSelectedGpuIds: (selectedGpuIds, selectedGpuIndexKind = null) =>
    set({
      selectedGpuIds,
      selectedGpuIndexKind:
        selectedGpuIds == null ? null : selectedGpuIndexKind,
    }),
  setExpandQuantizations: (expandQuantizations) => {
    saveBool(CHAT_EXPAND_QUANTIZATIONS_KEY, expandQuantizations);
    set({ expandQuantizations });
  },
  setShowAllQuantizations: (showAllQuantizations) => {
    saveBool(CHAT_SHOW_ALL_QUANTIZATIONS_KEY, showAllQuantizations);
    set({ showAllQuantizations });
  },
  setShowMemoryBar: (showMemoryBar) => {
    saveBool(CHAT_SHOW_MEMORY_BAR_KEY, showMemoryBar);
    set({ showMemoryBar });
  },
  setPickerExpandLoaded: (pickerExpandLoaded) => {
    saveBool(PICKER_EXPAND_LOADED_KEY, pickerExpandLoaded);
    set({ pickerExpandLoaded });
  },
  setPickerMonochromeIcons: (pickerMonochromeIcons) => {
    saveBool(PICKER_MONOCHROME_ICONS_KEY, pickerMonochromeIcons);
    set({ pickerMonochromeIcons });
  },
  setFitOnDeviceOnly: (fitOnDeviceOnly) => {
    saveBool(MODELS_FIT_ON_DEVICE_ONLY_KEY, fitOnDeviceOnly);
    set({ fitOnDeviceOnly });
  },
  setPendingAudio: (base64, name) =>
    set({ pendingAudioBase64: base64, pendingAudioName: name }),
  clearPendingAudio: () =>
    set({ pendingAudioBase64: null, pendingAudioName: null }),
  setPendingImageEditReference: (pendingImageEditReference) =>
    set({ pendingImageEditReference }),
  clearPendingImageEditReference: () =>
    set({ pendingImageEditReference: null }),
  setContextUsage: (contextUsage) =>
    set((state) => {
      const stamped =
        contextUsage && !contextUsage.modelId && state.params.checkpoint
          ? { ...contextUsage, modelId: state.params.checkpoint }
          : contextUsage;
      if (!state.activeThreadId) return { contextUsage: stamped };
      const next = { ...state.contextUsageByThreadId };
      if (stamped) {
        next[state.activeThreadId] = stamped;
      } else {
        delete next[state.activeThreadId];
      }
      return { contextUsage: stamped, contextUsageByThreadId: next };
    }),
  setExternalContextWindow: (checkpoint, window, displayOnly) =>
    set((state) => {
      const known = state.externalContextWindows[checkpoint];
      if (window === null) {
        if (!known) return state;
        const { [checkpoint]: _cleared, ...rest } = state.externalContextWindows;
        return { externalContextWindows: rest };
      }
      return known?.window === window && known.displayOnly === displayOnly
        ? state
        : {
            externalContextWindows: {
              ...state.externalContextWindows,
              [checkpoint]: { window, displayOnly },
            },
          };
    }),
  setThreadContextUsage: (threadId, usage) =>
    set((state) => {
      if (!usage) {
        if (!Object.hasOwn(state.contextUsageByThreadId, threadId)) return state;
        const next = { ...state.contextUsageByThreadId };
        delete next[threadId];
        return { contextUsageByThreadId: next };
      }
      return {
        contextUsageByThreadId: {
          ...state.contextUsageByThreadId,
          [threadId]:
            usage.modelId || !state.params.checkpoint
              ? usage
              : { ...usage, modelId: state.params.checkpoint },
        },
      };
    }),
})));

function changedPills(field: ModelPillKey, enabled: boolean): ModelPills {
  return {
    [field]: enabled,
    ...(enabled && field !== "webFetchToolsEnabled" && field !== "deepResearchEnabled"
      ? { deepResearchEnabled: false }
      : {}),
  };
}

// Both local and received edits must change the whole mode together. Only the
// originating setter writes the individual preferences back to Studio.
function pillChange(
  state: ChatRuntimeStore,
  field: ModelPillKey,
  enabled: boolean,
): Partial<ChatRuntimeStore> {
  const queuedSettingsEpoch = state.queuedSettingsEpoch + 1;
  const deepResearchEnabled = field === "deepResearchEnabled" && enabled;
  if (deepResearchEnabled) {
    rememberFullAccess(false);
    useCreateImageStore.getState().setEnabled(false);
    const permissionMode = threadScopedOverride("permissionMode") ?? loadPermissionMode();
    return {
      ...changedPills(field, enabled),
      mcpChatEpoch: state.mcpChatEpoch + 1,
      codeToolsDeclinedUnderFullAccess: false,
      bypassPermissions: false,
      permissionMode,
      chatFullAccessPreviousMode: null,
      chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + 1,
      chatFullAccessPendingRunId: null,
      chatFullAccessGrants: revokeChatFullAccessAndForget(state),
      confirmToolCalls:
        permissionMode === "ask" || permissionMode === "auto",
      queuedSettingsEpoch,
    };
  }
  return {
    ...changedPills(field, enabled),
    ...(field === "mcpEnabledForChat" || field === "deepResearchEnabled"
      ? { mcpChatEpoch: state.mcpChatEpoch + 1 }
      : {}),
    ...(field === "codeToolsEnabled"
      ? { codeToolsDeclinedUnderFullAccess: !enabled && state.permissionMode === "full" }
      : {}),
    queuedSettingsEpoch,
  };
}

function queuedSettingsPatches(): SettingsPatch[] {
  return [pendingPatch, preHydrationPatch, retryCandidate].filter(
    (patch): patch is SettingsPatch => patch !== null,
  );
}

// Copy nested maps: a queued row can be the store's live entry.
function discardSupersededParams(
  checkpoint: string,
  received: PersistedInferenceParams,
  replacePreset: boolean,
  samplingHolds: Record<string, unknown> | undefined,
  order: EditOrder | undefined,
): void {
  const keys = new Set(Object.keys(received));
  const globalKeys = [...keys].filter((key) => acceptEdit(key, order));
  const holds = Object.keys(samplingHolds ?? {}).filter((key) => acceptEdit(`hold:${key}`, order));
  const replaceSource = holds.length && acceptEdit("activePresetSource", order);
  for (const patch of queuedSettingsPatches()) {
    if (patch.inferenceParams && globalKeys.length) {
      const remaining = { ...patch.inferenceParams };
      for (const key of globalKeys) delete remaining[key as PersistedInferenceParamKey];
      if (hasKeys(remaining)) patch.inferenceParams = remaining;
      else delete patch.inferenceParams;
    }
    if (checkpoint && patch.inferenceParamsByModel?.[checkpoint] && keys.size) {
      const remaining = withoutRememberedModelKeys(patch.inferenceParamsByModel, checkpoint, keys);
      if (hasKeys(remaining)) patch.inferenceParamsByModel = remaining;
      else delete patch.inferenceParamsByModel;
    }
    if (checkpoint && patch.forgetInferenceParamsByModel?.[checkpoint] && keys.size) {
      const remaining = { ...patch.forgetInferenceParamsByModel };
      remaining[checkpoint] = remaining[checkpoint].filter((key) => !keys.has(key));
      if (!remaining[checkpoint].length) delete remaining[checkpoint];
      if (hasKeys(remaining)) patch.forgetInferenceParamsByModel = remaining;
      else delete patch.forgetInferenceParamsByModel;
    }
    if (patch.presetEditedKeys && holds.length) {
      const remaining = { ...patch.presetEditedKeys };
      for (const key of holds) delete remaining[key as RecommendedSamplingKey];
      if (hasKeys(remaining)) patch.presetEditedKeys = remaining;
      else delete patch.presetEditedKeys;
    }
    if (replacePreset) delete patch.activePreset;
    if (replaceSource) delete patch.activePresetSource;
  }
}

const clearChatFullAccessOnAuthChange = () => useChatRuntimeStore.getState().clearChatFullAccessGrants();
if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, clearChatFullAccessOnAuthChange);
  window.addEventListener(AUTH_SESSION_STORED_EVENT, clearChatFullAccessOnAuthChange);
  window.addEventListener("storage", (event) => {
    if (event.key === null || event.key.startsWith(ALWAYS_ALLOW_PREFIX)) {
      useChatRuntimeStore.setState((state) => ({
        alwaysAllowToolsBySession: loadAlwaysAllowed(state.alwaysAllowToolsBySession, temporaryChatSettings, event.key),
        chatPermissionChoiceVersion: state.chatPermissionChoiceVersion + (event.newValue === null ? 1 : 0),
      }));
      return;
    }
    if (event.key !== CROSS_WINDOW_EDIT_KEY || !event.newValue) return;
    let edit: {
      key?: unknown;
      raw?: unknown;
      revision?: unknown;
      nonce?: unknown;
      checkpoint?: unknown;
      rememberedMaxTokens?: unknown;
      forgetKeys?: unknown;
      apps?: unknown;
      samplingHolds?: unknown;
    };
    try {
      edit = JSON.parse(event.newValue);
    } catch {
      return;
    }
    if (!edit || typeof edit !== "object") return;
    const order = typeof edit.revision === "number" && Number.isSafeInteger(edit.revision) &&
      typeof edit.nonce === "number" ? { revision: edit.revision, nonce: edit.nonce } : undefined;
    if (edit.key === CROSS_WINDOW_PARAMS_EDIT && typeof edit.raw === "string") {
      adoptParamsFromAnotherWindow(edit.raw, edit, order);
      return;
    }
    const match = CROSS_WINDOW_SETTINGS.find(([key]) => key === edit.key);
    if (!match || typeof edit.raw !== "string" || !acceptEdit(match[0], order)) return;
    const [, field, parse] = match;
    const state = useChatRuntimeStore.getState();
    const value = parse(edit.raw);
    const protectedPills: ModelPillKey[] = [];
    for (const patch of queuedSettingsPatches()) delete patch[field];
    if (isClampedPillKey(field) || field === "mcpEnabledForChat") {
      const defaults = changedPills(field, value === true);
      for (const key of MODEL_PILL_KEYS) {
        if (defaults[key] === undefined) continue;
        if (key !== field && !acceptEdit(MIRRORED_SETTINGS[key].storageKey, order)) {
          delete defaults[key];
          protectedPills.push(key);
          continue;
        }
        scalarSettingMutationVersions[key] += 1;
        for (const patch of queuedSettingsPatches()) {
          delete patch[key];
          if (key === "mcpEnabledForChat" && automaticMcpCaps.delete(patch)) {
            delete patch.maxToolCallsPerMessage;
          }
        }
        if (isHeldThreadScopedField(key)) hydratedDefaultsByHeldField.set(key, defaults[key]);
      }
      if (field === "mcpEnabledForChat") {
        if (typeof edit.apps === "string") writeStorageValue(CHAT_MCP_SERVER_IDS_KEY, edit.apps);
        const ids = MCP_SERVER_IDS_SETTING.decode(readStorageValue(CHAT_MCP_SERVER_IDS_KEY) ?? "");
        // If no list is known yet, the loading one is the saved choice.
        if (ids) scalarSettingMutationVersions.mcpChatServerIds += 1;
        for (const patch of queuedSettingsPatches()) {
          if (ids && patch.mcpChatServerIds) patch.mcpChatServerIds = ids as string[];
        }
      }
      if (globalThreadScopedDefaults) {
        globalThreadScopedDefaults = { ...globalThreadScopedDefaults, ...defaults };
      }
      if (appSelectionOwnsPill(state, field) || openChatHolds(field)) return;
      if (field === "mcpEnabledForChat" && !openChatHolds("mcpChatServerIds")) {
        useChatRuntimeStore.setState({ mcpChatServerIds: defaultChatApps() });
      }
      // On New chat, a model's remembered choice beats another model's edit.
      const current = state.params.checkpoint;
      if (typeof edit.checkpoint === "string" && edit.checkpoint !== current &&
          MODEL_PILL_KEYS.some((key) => {
            if (defaults[key] === undefined) return false;
            const saved = rememberedModelPill(key, current);
            return saved !== undefined && saved !== defaults[key];
          })) return;
    }
    if (isClampedPillKey(field) && isPillClampedOff(state, field)) return;
    if (value === true) {
      if (field === "deepResearchEnabled") {
        if (hasPinnedResearchConflict()) return;
      } else if (field !== "webFetchToolsEnabled" && state.deepResearchEnabled &&
                 openChatHolds("deepResearchEnabled")) return;
    }
    if (isClampedPillKey(field) || field === "mcpEnabledForChat") {
      const patch = pillChange(state, field, value === true);
      for (const key of protectedPills) delete patch[key];
      Object.assign(patch, pausePillsForResearch(state, patch));
      if (field === "toolsEnabled" && isKimiCheckpoint(state.params.checkpoint)) {
        if (openChatHolds("reasoningEnabled")) {
          if (value && state.reasoningEnabled) return;
        } else {
          noteConstraintSuppressedThreadField("reasoningEnabled");
          patch.reasoningEnabled = !value;
        }
      }
      if (patch.mcpEnabledForChat !== undefined && patch.mcpEnabledForChat !== state.mcpEnabledForChat) {
        receivedMcpTransition = patch.mcpEnabledForChat;
      }
      useChatRuntimeStore.setState(patch);
    } else {
      scalarSettingMutationVersions[field] += 1;
      useChatRuntimeStore.setState({
        [field]: value,
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      });
    }
  });
}

function openChatHolds(key: ThreadScopedSettingKey): boolean {
  return isHeldThreadScopedField(key) || threadScopedOverride(key) !== undefined;
}

function chatEndedResearch(): boolean {
  return (heldThreadScopedParamValue("deepResearchEnabled") ??
    activeThreadScopedSettings?.deepResearchEnabled) === false;
}

function chatPicksResearchOverTools(): boolean {
  return activeThreadScopedSettings?.researchOverTools === true ||
    heldThreadScopedParamValue("researchOverTools") === true;
}

function hasPinnedResearchConflict(): boolean {
  if (appSelectionOwnsPill(useChatRuntimeStore.getState(), "deepResearchEnabled")) return true;
  if (chatPicksResearchOverTools()) return false;
  return MODEL_PILL_KEYS.some(
    (key) =>
      key !== "deepResearchEnabled" &&
      firstSetThreadScopedValue(heldThreadScopedParamValue(key), threadScopedOverride(key)) === true,
  );
}

function applyReceivedSamplingPolicy(
  state: ChatRuntimeStore,
  patch: Partial<ChatRuntimeStore>,
  adopted: PersistedInferenceParams,
  holds: Record<string, unknown> | undefined,
  preset: PersistedInferenceParams | null,
): void {
  const changesConfig = (state.activePresetSource === "custom" || !!state.receivedPreset) &&
    !isSamePresetConfig(state.params, { ...state.params, ...adopted });
  if (preset) {
    patch.receivedPreset = RECOMMENDED_SAMPLING_KEYS.some((key) => holds?.[key] === true)
      ? preset : null;
  } else if (state.receivedPreset && (changesConfig || hasKeys(holds ?? {}))) {
    patch.receivedPreset = null;
  }
  const changesCustomPreset = state.activePresetSource === "custom" && changesConfig;
  if (holds || changesCustomPreset) {
    // Holds cover unmoved keys too; chat snapshots restore over these defaults.
    const held = new Set(
      state.activePresetSource === "custom" ? RECOMMENDED_SAMPLING_KEYS : state.presetEditedKeys,
    );
    let moved = changesCustomPreset;
    for (const key of RECOMMENDED_SAMPLING_KEYS) {
      const hold = holds?.[key];
      if (typeof hold !== "boolean") continue;
      if (!state.settingsHydrated) {
        if (hold) releasedBeforeHydration.delete(key);
        else releasedBeforeHydration.add(key);
      }
      if (hold !== held.has(key) || preset || !state.settingsHydrated) moved = true;
      if (hold) held.add(key);
      else held.delete(key);
    }
    if (moved) {
      activePresetMutationVersion += 1;
      activePresetSourceMutationVersion += 1;
      patch.activePreset = "Default";
      patch.activePresetSource = held.size ? "modified" : "builtin-default";
      patch.presetEditedKeys = [...held];
      presetForgottenKeys = [];
    }
  }
}

let deferredPreset: {
  checkpoint: string;
  values: PersistedInferenceParams;
  holds: Record<string, unknown>;
} | null = null;

function noteReceivedParams(
  state: ChatRuntimeStore,
  checkpoint: string,
  received: PersistedInferenceParams,
): void {
  for (const key of Object.keys(received) as PersistedInferenceParamKey[]) {
    const version = ++inferenceParamMutationVersions()[key];
    if (!state.settingsHydrated) receivedParamVersions.set(key, { version, checkpoint });
  }
  noteThreadScopedDefaults(received);
}

function takeDeferredPreset(state: ChatRuntimeStore, modelId: string) {
  const preset = deferredPreset;
  if (preset?.checkpoint !== modelId) return;
  deferredPreset = null;
  if (!state.rememberParamsPerModel) return;
  modelsShowingPresetPick.add(modelId);
  if (typeof preset.values.maxTokens === "number" && preset.holds.maxTokens === true) {
    receivedTokenLimit = { checkpoint: modelId, value: preset.values.maxTokens };
  }
  const policy: Partial<ChatRuntimeStore> = {};
  applyReceivedSamplingPolicy(state, policy, preset.values, preset.holds, preset.values);
  noteReceivedParams(state, modelId, preset.values);
  return { values: preset.values, policy };
}

function adoptParamsFromAnotherWindow(
  raw: string,
  { checkpoint, rememberedMaxTokens, forgetKeys, samplingHolds }: {
    checkpoint?: unknown;
    rememberedMaxTokens?: unknown;
    forgetKeys?: unknown;
    samplingHolds?: unknown;
  },
  order: EditOrder | undefined,
): void {
  let changed: Record<string, unknown>;
  try {
    changed = JSON.parse(raw);
    if (!changed || typeof changed !== "object" || Array.isArray(changed)) return;
  } catch {
    return;
  }
  const state = useChatRuntimeStore.getState();
  if (typeof checkpoint !== "string") return;
  // A superseded pick may clear old overrides but must not displace a newer preset.
  const stalePreset = Array.isArray(forgetKeys) && !acceptEdit("activePreset", order);
  const live = !stalePreset && checkpoint === state.params.checkpoint;
  const received: PersistedInferenceParams = {};
  const adopted: PersistedInferenceParams = {};
  for (const key of REMEMBERED_INFERENCE_PARAM_KEYS) {
    if (!(key in changed) || !acceptEdit(`model:${checkpoint}:${key}`, order)) continue;
    (received as Record<string, unknown>)[key] = changed[key];
    if (!live) continue;
    if (isThreadScopedParamKey(key) && openChatHolds(key)) continue;
    (adopted as Record<string, unknown>)[key] = changed[key];
  }
  const holds = !stalePreset && isPlainObject(samplingHolds)
    ? Object.fromEntries(RECOMMENDED_SAMPLING_KEYS
        .filter((key) => typeof samplingHolds[key] === "boolean" && acceptEdit(`hold:${checkpoint}:${key}`, order))
        .map((key) => [key, samplingHolds[key]]))
    : undefined;
  if (!hasKeys(received) && !hasKeys(holds ?? {})) return;
  if (state.rememberParamsPerModel) notePickedForModel(checkpoint, received, order);
  if (live) noteReceivedParams(state, checkpoint, received);
  const windowSize = rememberedWindow(checkpoint);
  const displayCap = windowSize ?? externalDisplayCap(checkpoint);
  const maxIntent = !Array.isArray(forgetKeys) && rememberedMaxTokens === REMEMBERED_MAX_TOKENS_MAX;
  if (live && holds?.maxTokens === false) receivedTokenLimit = null;
  else if (live && typeof received.maxTokens === "number") {
    receivedTokenLimit = {
      checkpoint,
      value: maxIntent ? REMEMBERED_MAX_TOKENS_MAX : received.maxTokens,
    };
  }
  if (displayCap !== null && typeof adopted.maxTokens === "number") {
    adopted.maxTokens = maxIntent ? displayCap : Math.min(adopted.maxTokens, displayCap);
  }
  // Defaults replay reads model memory first; merge without a persisting setter.
  const modelId = checkpoint;
  const remembered: PersistedInferenceParams = modelId && state.rememberParamsPerModel
    ? pickRememberedChanges(received)
    : {};
  if (typeof remembered.maxTokens === "number") {
    if (maxIntent) remembered.maxTokens = REMEMBERED_MAX_TOKENS_MAX;
    else if (rememberedMaxTokens === undefined) {
      remembered.maxTokens = recordMaxTokensAsMax(remembered, windowSize).maxTokens;
    }
  }
  const patch: Partial<ChatRuntimeStore> = {};
  const presetKeys = Array.isArray(forgetKeys)
    ? Object.keys(getPresetOwnedParams(state.params)).filter((key) => key in received && forgetKeys.includes(key))
    : null;
  discardSupersededParams(checkpoint, received, !!presetKeys && !stalePreset, holds, order);
  const preset = !stalePreset && presetKeys?.length
    ? Object.fromEntries(Object.entries(received).filter(([key]) => presetKeys.includes(key)))
    : null;
  if (preset) deferredPreset = null;
  if (live) {
    applyReceivedSamplingPolicy(state, patch, adopted, holds, preset);
  } else if (!stalePreset && modelId && state.rememberParamsPerModel) {
    const prior = deferredPreset?.checkpoint === modelId ? deferredPreset : null;
    if (preset || prior) {
      const values: PersistedInferenceParams = { ...prior?.values, ...preset };
      if (!preset) {
        for (const key of PERSISTED_INFERENCE_PARAM_KEYS) {
          if (key in received || holds?.[key] === false) delete values[key];
        }
      }
      deferredPreset = { checkpoint: modelId, values, holds: { ...prior?.holds, ...holds } };
    }
  }
  if (modelId && state.rememberParamsPerModel && presetKeys) {
    const keys = new Set(presetKeys);
    if (!stalePreset && presetKeys.length) modelsShowingPresetPick.add(modelId);
    if (!state.settingsHydrated) forgetBeforeHydration(modelId, keys);
    patch.paramsByModel = withoutRememberedModelKeys(state.paramsByModel, modelId, keys);
  } else if (modelId && hasKeys(remembered)) {
    keepEditedSamplingFromForget(state, modelId, remembered);
    if (!state.settingsHydrated) {
      modelParamEditsBeforeHydration.set(modelId, {
        ...modelParamEditsBeforeHydration.get(modelId),
        ...remembered,
      });
    }
    const next = {
      ...state.paramsByModel,
      [modelId]: { ...state.paramsByModel[modelId], ...remembered },
    };
    patch.paramsByModel = trackParamsByModel(state, next, modelId) ?? next;
  }
  if (hasKeys(adopted)) {
    patch.params = { ...state.params, ...adopted };
    patch.queuedSettingsEpoch = state.queuedSettingsEpoch + 1;
  }
  if (hasKeys(patch)) useChatRuntimeStore.setState(patch);
}

function applyRememberedModelPills(state: ChatRuntimeStore, keepConnectionTools = false): void {
  const checkpoint = state.params.checkpoint;
  if (threadScopedSettingsThreadId !== null || pendingPairingThreadId !== null) return;
  if (state.modelLoading || !checkpoint) return;
  const all = loadModelPills();
  const remembered = all[checkpoint];
  // Pills the previous model set and this one never saved revert to the installation's.
  const left =
    modelPillsAppliedFor !== null && modelPillsAppliedFor !== checkpoint
      ? (all[modelPillsAppliedFor] ?? {})
      : undefined;
  if (!remembered && !left) return;
  const patch: Partial<Record<ModelPillKey, boolean>> = {};
  for (const key of MODEL_PILL_KEYS) {
    if (isClampedPillKey(key) && isPillClampedOff(state, key)) continue;
    // The connection already resolved its own tool defaults. Only Apps still needs replay.
    if (keepConnectionTools && key !== "mcpEnabledForChat") continue;
    if (appSelectionOwnsPill(state, key) || temporaryChatHoldsPill(state, key)) continue;
    if (key === "deepResearchEnabled" && state.permissionMode === "full") continue;
    const value =
      remembered?.[key] ??
      (left && (key in left || !remembered) ? installationPill(checkpoint, key) : undefined);
    if (key === "deepResearchEnabled" && value && createImageHoldsResearch()) continue;
    if (typeof value === "boolean" && ownPill(state, key) !== value) {
      patch[key] = value;
      if (remembered?.[key] !== undefined && !(key in modelPillsUnderneath)) {
        modelPillsUnderneath[key] = ownPill(state, key);
      }
    }
  }
  modelPillsAppliedFor = remembered ? checkpoint : null;
  if (!remembered) modelPillsUnderneath = {};
  const searchReplaces =
    patch.toolsEnabled &&
    !(patch.deepResearchEnabled ?? state.deepResearchEnabled) &&
    thinkingExcludesSearch(state);
  if (hasKeys(patch)) {
    useChatRuntimeStore.setState({
      ...patch,
      ...(searchReplaces ? { reasoningEnabled: false } : {}),
      queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
    });
  }
}

/** Hosted models get no installation fallback: their defaults are the provider's. */
function pillsUnderMemory(checkpoint: string): ModelPills {
  const keys = new Set<string>([
    ...Object.keys(loadModelPills()[checkpoint] ?? {}),
    ...Object.keys(modelPillsUnderneath),
  ]);
  const out: ModelPills = {};
  for (const key of MODEL_PILL_KEYS) {
    if (!keys.has(key)) continue;
    const value =
      loadOptionalBool(MIRRORED_SETTINGS[key].storageKey) ??
      modelPillsUnderneath[key] ??
      (isExternalModelId(checkpoint) ? undefined : installationPill(checkpoint, key));
    if (value !== undefined) out[key] = value;
  }
  return out;
}

function reconcileModelPills(state: ChatRuntimeStore, prev: ChatRuntimeStore): void {
  if (threadScopedSettingsThreadId !== null) {
    if (pillsUnpairedOn !== null && globalThreadScopedDefaults !== null) {
      globalThreadScopedDefaults = {
        ...globalThreadScopedDefaults,
        ...pillsUnderMemory(pillsUnpairedOn),
      } as ThreadScopedSettings;
    }
    pillsUnpairedOn = null;
    modelPillsAppliedFor = null;
    modelPillsUnderneath = {};
    return;
  }
  if (pendingPairingThreadId === null) pillsUnpairedOn = state.params.checkpoint || null;
  if (
    state.params.checkpoint !== prev.params.checkpoint ||
    (prev.modelLoading && !state.modelLoading) ||
    (state.settingsHydrated && !prev.settingsHydrated) ||
    CLAMPED_PILL_KEYS.some((key) => isPillClampedOff(state, key) !== isPillClampedOff(prev, key))
  ) {
    const keepConnectionTools =
      prev.modelLoading && !state.modelLoading &&
      state.params.checkpoint === prev.params.checkpoint &&
      isExternalModelId(state.params.checkpoint);
    applyRememberedModelPills(state, keepConnectionTools);
  }
}

function externalDisplayCap(checkpoint: string): number | null {
  const selection = parseExternalModelId(checkpoint);
  if (!selection) return null;
  const provider = useExternalProvidersStore.getState().providers.find(
    (candidate) => candidate.id === selection.providerId,
  );
  if (!provider || externalServedWindowPending(
    provider.providerType, selection.modelId, provider.maxOutputTokens, provider,
  )) return null;
  return getExternalMaxOutputTokens(
    provider.providerType, selection.modelId, provider.maxOutputTokens, provider,
  );
}

function externalAtMax(checkpoint: string, maxTokens: number): boolean {
  const selection = parseExternalModelId(checkpoint);
  const provider = selection
    ? useExternalProvidersStore
        .getState()
        .providers.find((candidate) => candidate.id === selection.providerId)
    : null;
  if (!selection || !provider) return false;
  return (
    externalMaxTokensUnboundedAtMax(
      provider.providerType,
      selection.modelId,
      provider.maxOutputTokens,
    ) &&
    maxTokens >=
      getExternalMaxOutputTokens(
        provider.providerType,
        selection.modelId,
        provider.maxOutputTokens,
        provider,
      )
  );
}

export function followServedWindow(changes: readonly ServedWindowChange[]): void {
  const state = useChatRuntimeStore.getState();
  const selection = parseExternalModelId(state.params.checkpoint);
  if (!selection) return;
  const provider = useExternalProvidersStore
    .getState()
    .providers.find((candidate) => candidate.id === selection.providerId);
  if (!provider) return;
  const change = changes.find(
    (candidate) =>
      candidate.connectionId === provider.id &&
      candidate.baseUrl === servedWindowBaseUrl(provider.baseUrl) &&
      candidate.modelId === selection.modelId.trim(),
  );
  if (!change) return;
  const capAt = (window: number | null) =>
    externalMaxOutputTokensAtWindow(
      provider.providerType,
      selection.modelId,
      provider.maxOutputTokens,
      window,
    );
  const current = state.params.maxTokens;
  // A choice clamped to the old window looks like Max; reproject the received value.
  const received = liveReceivedLimit(state, capAt(change.next));
  if (received !== undefined) {
    if (received !== current) {
      useChatRuntimeStore.setState({
        params: { ...state.params, maxTokens: received },
        queuedSettingsEpoch: state.queuedSettingsEpoch + 1,
      });
    }
    return;
  }
  // First read: only the old top was Max; anything above it was chosen.
  const atMax =
    (change.previous === null ? current === capAt(null) : current >= capAt(change.previous)) &&
    externalMaxTokensUnboundedAtMax(
      provider.providerType,
      selection.modelId,
      provider.maxOutputTokens,
    );
  // An unknown window isn't a smaller one: a chosen value waits for the next read.
  if (change.next === null && !atMax) return;
  const maxTokens = atMax ? capAt(change.next) : Math.min(current, capAt(change.next));
  if (maxTokens !== current) {
    state.setParams({ ...state.params, maxTokens }, { persist: false });
  }
}

function maxOnSelectedServedWindow(state: ChatRuntimeStore, prev: ChatRuntimeStore): void {
  const selected =
    state.params.checkpoint !== prev.params.checkpoint ||
    (state.settingsHydrated && !prev.settingsHydrated);
  if (!selected) return;
  const selection = parseExternalModelId(state.params.checkpoint);
  if (!selection) return;
  const provider = useExternalProvidersStore
    .getState()
    .providers.find((candidate) => candidate.id === selection.providerId);
  if (!provider) return;
  ensureServedWindow(provider);
  const window = servedWindowFor(provider, selection.modelId);
  if (
    window === undefined ||
    !externalMaxTokensUnboundedAtMax(
      provider.providerType,
      selection.modelId,
      provider.maxOutputTokens,
    )
  ) {
    return;
  }
  const capAt = (served: number | null) =>
    externalMaxOutputTokensAtWindow(
      provider.providerType,
      selection.modelId,
      provider.maxOutputTokens,
      served,
    );
  const maxTokens = capAt(window);
  if (liveReceivedLimit(state, maxTokens) !== undefined) return;
  if (state.params.maxTokens === capAt(null) && maxTokens !== state.params.maxTokens) {
    state.setParams({ ...state.params, maxTokens }, { persist: false });
  }
}

const unsubscribeServedWindows = subscribeServedWindows(followServedWindow);
const unsubscribeServedWindowMax = useChatRuntimeStore.subscribe(maxOnSelectedServedWindow);
const unsubscribeHfTokenMirror = mirrorHfTokenInto(useChatRuntimeStore);
const unsubscribeMcpToolCallCap = useChatRuntimeStore.subscribe(
  reconcileMcpToolCallCap,
);
const unsubscribeModelPills = useChatRuntimeStore.subscribe(reconcileModelPills);
if (import.meta.hot) {
  import.meta.hot.dispose(unsubscribeServedWindows);
  import.meta.hot.dispose(unsubscribeServedWindowMax);
  import.meta.hot.dispose(unsubscribeHfTokenMirror);
  import.meta.hot.dispose(unsubscribeMcpToolCallCap);
  import.meta.hot.dispose(unsubscribeModelPills);
  import.meta.hot.dispose(() => {
    window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, clearChatFullAccessOnAuthChange);
    window.removeEventListener(AUTH_SESSION_STORED_EVENT, clearChatFullAccessOnAuthChange);
  });
}

export function resolveSpeculativeSettingsForLoad({
  usePersistedPreference = false,
}: {
  usePersistedPreference?: boolean;
} = {}): {
  speculativeType: string | null;
  specDraftNMax: number | null;
} {
  const state = useChatRuntimeStore.getState();
  const speculativeType = usePersistedPreference
    ? readPersistedSpeculativeType()
    : (state.speculativeType ?? readPersistedSpeculativeType());
  return {
    speculativeType,
    specDraftNMax:
      !usePersistedPreference &&
      speculativeType != null &&
      DRAFT_N_MAX_SPEC_TYPES.has(speculativeType)
        ? state.specDraftNMax
        : null,
  };
}

export function syncKeepModelsLoaded(mode: unknown): void {
  if (mode !== "off" && mode !== "fit" && mode !== "always") return;
  const keep = mode !== "off";
  if (useChatRuntimeStore.getState().keepModelsLoaded !== keep) {
    useChatRuntimeStore.getState().setKeepModelsLoaded(keep);
  }
}

export function isOnNewChatModel(
  state: Pick<ChatRuntimeStore, "params" | "activeGgufVariant" | "newChatModel">,
): boolean {
  const { modelId, ggufVariant } = state.newChatModel;
  return (
    state.params.checkpoint === modelId &&
    (ggufVariant === null || ggufVariant === state.activeGgufVariant)
  );
}

/** A finished load never reaches setCheckpoint as a change: setParams moved the checkpoint first. */
export function noteLoadedModelForNewChat(model: NewChatModel, pickedInChat: boolean): void {
  const current = useChatRuntimeStore.getState().newChatModel;
  const same = current.modelId === model.modelId && current.ggufVariant === model.ggufVariant;
  if (pickedInChat && current.modelId !== "" && !same) return;
  saveLastExternalCheckpoint(null);
  useChatRuntimeStore.setState({ newChatModel: model });
}

export async function readLoadedStatus(
  read: () => Promise<void>,
  pickedInChat: boolean,
): Promise<void> {
  const kept = useChatRuntimeStore.getState().newChatModel;
  await read();
  if (pickedInChat && useChatRuntimeStore.getState().newChatModel.modelId === kept.modelId) {
    useChatRuntimeStore.setState({ newChatModel: kept });
  }
}

export function forgetNewChatModel(gone: (modelId: string) => boolean = () => true): void {
  const { modelId } = useChatRuntimeStore.getState().newChatModel;
  if (!(modelId && gone(modelId))) return;
  if (isExternalModelId(modelId)) saveLastExternalCheckpoint(null);
  useChatRuntimeStore.setState({ newChatModel: NO_NEW_CHAT_MODEL });
}

/** Call before an eject and its result after: unloading one quant renames the other. */
export function trackNewChatModelEject(): (ejected: readonly string[]) => void {
  const { loadedModels, newChatModel } = useChatRuntimeStore.getState();
  const { modelId, ggufVariant } = newChatModel;
  const served = servedCheckpoint(loadedModels, modelId, ggufVariant);
  const copies = loadedModels.filter((m) =>
    modelIdsMatch(withoutNamedQuant(m.checkpoint ?? m.id, m.quant), modelId),
  );
  return (ejected) =>
    forgetNewChatModel(
      (id) =>
        id === modelId &&
        !isExternalModelId(id) &&
        ejected.some((name) => (copies.length > 1 ? name === served : modelIdsMatch(id, name))),
    );
}

export function clearDeletedProviderSelection(providerId: string): void {
  const saved = parseExternalModelId(loadLastExternalCheckpoint());
  if (saved?.providerId === providerId) {
    saveLastExternalCheckpoint(null);
  }
  const runtime = useChatRuntimeStore.getState();
  if (parseExternalModelId(runtime.newChatModel.modelId)?.providerId === providerId) {
    useChatRuntimeStore.setState({ newChatModel: NO_NEW_CHAT_MODEL });
  }
  if (parseExternalModelId(runtime.params.checkpoint)?.providerId === providerId) {
    runtime.clearCheckpoint({ persist: false, preserveChatRuns: true });
  }
}

onMcpDataCleared((toolPrefix) => useChatRuntimeStore.getState().forgetToolsAllowed(toolPrefix));
