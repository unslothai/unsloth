// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import { reserveKeepaliveBody } from "@/lib/keepalive-budget";
import type {
  ChatPresetSource,
  RecommendedSamplingKey,
} from "../presets/preset-policy";
import type {
  PermissionMode,
  SandboxLevel,
  RagAutoInject,
  RagMode,
  RagSource,
  ReasoningEffort,
} from "../stores/chat-runtime-store";
import type {
  ResearchMcpSource,
  ResearchWebsitePolicy,
} from "../types/research";
import type { PersistedInferenceParams } from "../types/runtime";
import {
  ChatSettingsRequestError,
  asBodyTransportFailure,
  isAbortOrTimeout,
} from "../utils/settings-retry";

export type { PersistedInferenceParams };

export interface PersistedChatPreset {
  name: string;
  params: PersistedInferenceParams;
  loadConfig?: Record<string, unknown>;
}

export interface PersistedChatSettings {
  /** Ordered sidebar chat/pair IDs, shared by clients of this installation. */
  pinnedChatIds?: string[];
  inferenceParams?: PersistedInferenceParams;
  inferenceParamsByModel?: Record<string, PersistedInferenceParams>;
  /** Outgoing only: per model id, keys of the entry above the server drops before merging the rest. */
  forgetInferenceParamsByModel?: Record<string, string[]>;
  rememberParamsPerModel?: boolean;
  customPresets?: PersistedChatPreset[];
  /** Outgoing only: per preset name, the preset to save in its place, or null to delete it. */
  editCustomPresets?: Record<string, PersistedChatPreset | null>;
  activePreset?: string;
  activePresetSource?: ChatPresetSource;
  /** Per key, so edits from two tabs merge; `false` clears a key. */
  presetEditedKeys?: Partial<Record<RecommendedSamplingKey, boolean>>;
  autoTitle?: boolean;
  reasoningEffort?: ReasoningEffort;
  preserveThinking?: boolean;
  collapseHtmlArtifacts?: boolean;
  allowArtifactNetworkAccess?: boolean;
  /** web_search also returns image results the model can place inline. */
  searchImages?: boolean;
  autoHealToolCalls?: boolean;
  nudgeToolCalls?: boolean;
  deduplicateToolCalls?: boolean;
  maxToolCallsPerMessage?: number;
  toolCallTimeout?: number;
  reasoningEnabled?: boolean;
  toolsEnabled?: boolean;
  codeToolsEnabled?: boolean;
  imageToolsEnabled?: boolean;
  webFetchToolsEnabled?: boolean;
  deepResearchEnabled?: boolean;
  researchWebsitePolicy?: ResearchWebsitePolicy;
  researchMcpSources?: ResearchMcpSource[];
  researchModelTimeoutSeconds?: number;
  mcpEnabledForChat?: boolean;
  confirmToolCalls?: boolean;
  /** "full" (Full access) is session-only and never leaves the browser. */
  permissionMode?: Exclude<PermissionMode, "full">;
  sandboxLevel?: SandboxLevel;
  ragSource?: RagSource;
  ragMode?: RagMode;
  ragTopK?: number;
  ragAutoInject?: RagAutoInject;
  ragAutoInjectMinScore?: number;
  ragOcrScanned?: boolean;
  ragCaptionFigures?: boolean;
  speculativeType?: "auto" | "ngram" | "off";
  gpuMemoryMode?: "auto" | "manual";
  expandQuantizations?: boolean;
  showAllQuantizations?: boolean;
  fitOnDeviceOnly?: boolean;
  /** Local GGUF chats: drop oldest turns instead of erroring at the window. */
  autoCompactEnabled?: boolean;
  /** Off: a reply or Deep Research run stops once no tab follows it, instead of finishing on the server. */
  keepRunningWhenTabClosed?: boolean;
}

interface ChatSettingsResponse {
  settings: PersistedChatSettings;
}

interface ConditionalChatSettingsResponse extends ChatSettingsResponse {
  applied: boolean;
}

export type ChatSettingsPath = [keyof PersistedChatSettings, ...string[]];

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  const body = await response.json().catch((error: unknown) => {
    // A 200 cut off or aborted mid-body has no answer; invalid JSON (SyntaxError) still returns null.
    if (response.ok && (error instanceof TypeError || isAbortOrTimeout(error))) {
      throw asBodyTransportFailure(error);
    }
    return null;
  });
  if (!response.ok) {
    // Typed so the settings queue can tell server-down (keep patch) from rejection (drop fields).
    throw new ChatSettingsRequestError(
      formatApiErrorBody(body) ?? `Request failed (${response.status})`,
      response.status,
      body && typeof body === "object" && "detail" in body
        ? (body as { detail: unknown }).detail
        : null,
    );
  }
  return body as T;
}

// Reuse the last observed settings to send a guarded write before tab close.
// The compare-and-set response supplies a fresh snapshot on conflict.
let lastServerSettings: { epoch: number; settings: PersistedChatSettings } | undefined;

function rememberSettings(settings: PersistedChatSettings, epoch: number): PersistedChatSettings {
  if (getAuthSessionEpoch() === epoch) lastServerSettings = { settings, epoch };
  return settings;
}

export function lastObservedChatSettings(): PersistedChatSettings | undefined {
  return lastServerSettings?.epoch === getAuthSessionEpoch() ? lastServerSettings.settings : undefined;
}

export async function getChatSettings(
  options: { signal?: AbortSignal; keepalive?: boolean } = {},
): Promise<PersistedChatSettings> {
  const epoch = getAuthSessionEpoch();
  const response = await authFetch("/api/chat/settings", options);
  const data = await parseJsonOrThrow<ChatSettingsResponse>(response);
  return rememberSettings(data.settings, epoch);
}

export async function saveChatSettingsPatch(
  patch: PersistedChatSettings,
  options: { keepalive?: boolean } = {},
): Promise<PersistedChatSettings> {
  const epoch = getAuthSessionEpoch();
  const body = JSON.stringify(patch);
  // keepalive only under the Fetch standard's 64 KiB in-flight budget; over it every engine fails.
  const release = options.keepalive ? reserveKeepaliveBody(body) : null;
  try {
    const response = await authFetch("/api/chat/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body,
      keepalive: options.keepalive ? release !== null : undefined,
    });
    // The browser counts the body until the response has been read to the end.
    const data = await parseJsonOrThrow<ChatSettingsResponse>(response);
    return rememberSettings(data.settings, epoch);
  } finally {
    release?.();
  }
}

export async function saveChatSettingsPatchIfCurrent(
  expected: PersistedChatSettings,
  patch: PersistedChatSettings,
  expectedAbsent: Array<keyof PersistedChatSettings> = [],
  expectedAbsentPaths: ChatSettingsPath[] = [],
  options: {
    signal?: AbortSignal;
    requireSupport?: boolean;
    keepalive?: boolean;
    operationId?: string;
    unpinnedChatIds?: string[];
    cancelledOperationIds?: string[];
  } = {},
): Promise<{ settings: PersistedChatSettings; applied: boolean }> {
  const epoch = getAuthSessionEpoch();
  const body = JSON.stringify({
    expected,
    expectedAbsent,
    expectedAbsentPaths,
    patch,
    ...(options.operationId ? { operationId: options.operationId } : {}),
    ...(options.unpinnedChatIds
      ? { unpinnedChatIds: options.unpinnedChatIds }
      : {}),
    ...(options.cancelledOperationIds?.length
      ? { cancelledOperationIds: options.cancelledOperationIds }
      : {}),
  });
  const release = options.keepalive ? reserveKeepaliveBody(body) : null;
  try {
    const response = await authFetch("/api/chat/settings/compare-and-set", {
      signal: options.signal,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      keepalive: options.keepalive ? release !== null : undefined,
    });
    // 404 (--api-only) or 405 (browser SPA catch-all) means an older backend: report not applied.
    if (
      !options.requireSupport &&
      (response.status === 404 || response.status === 405)
    ) {
      return { settings: expected, applied: false };
    }
    const result = await parseJsonOrThrow<ConditionalChatSettingsResponse>(response);
    rememberSettings(result.settings, epoch);
    return result;
  } finally {
    release?.();
  }
}
