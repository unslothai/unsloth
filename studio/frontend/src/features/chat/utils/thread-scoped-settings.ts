// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Per-conversation chat settings, snapshotted onto the thread and reapplied on reopen.

import { normalizeSavedMinP } from "../lib/min-p-policy.ts";
import type {
  PermissionMode,
  RagAutoInject,
  RagMode,
  RagSource,
  ReasoningEffort,
} from "../stores/chat-runtime-store";
import { MAX_SAMPLING_SEED, type MinPMode } from "../types/runtime.ts";
import {
  isRecord,
  sanitizeBoundedNumber,
  sanitizeRagSource,
} from "./mirrored-chat-settings.ts";

/** Never "full": a chat's Full access is the separate `fullAccess` flag. */
export type ThreadPermissionMode = Exclude<PermissionMode, "full">;

// Both inference APIs accept up to 64 server IDs of at most 256 characters.
export const MAX_CHAT_MCP_SERVERS = 64;

export function boundedMcpServerIds(ids: readonly unknown[], imageServer?: string | null): string[] {
  const valid = ids.filter((id): id is string => typeof id === "string" && id.length <= 256);
  const unique = [...new Set(valid)];
  if (unique.length <= MAX_CHAT_MCP_SERVERS) return unique;
  const limited = unique.slice(0, MAX_CHAT_MCP_SERVERS);
  if (imageServer && unique.includes(imageServer) && !limited.includes(imageServer)) {
    limited[MAX_CHAT_MCP_SERVERS - 1] = imageServer;
  }
  return limited;
}

export const THREAD_SAMPLING_EDIT_MARKERS = {
  temperature: "temperatureEdited",
  topP: "topPEdited",
  topK: "topKEdited",
  minP: "minPEdited",
  presencePenalty: "presencePenaltyEdited",
} as const;

type ThreadSamplingEditMarker =
  (typeof THREAD_SAMPLING_EDIT_MARKERS)[keyof typeof THREAD_SAMPLING_EDIT_MARKERS];
const samplingEditMarkerKeys = Object.values(THREAD_SAMPLING_EDIT_MARKERS);
const samplingEditMarkers: ReadonlySet<string> = new Set(samplingEditMarkerKeys);

export function isThreadSamplingEditMarker(key: string): key is ThreadSamplingEditMarker {
  return samplingEditMarkers.has(key);
}

export interface ThreadScopedSettings
  extends Partial<Record<ThreadSamplingEditMarker, boolean>> {
  codexFastMode?: boolean;
  reasoningEnabled?: boolean;
  reasoningEffort?: ReasoningEffort;
  toolsEnabled?: boolean;
  codeToolsEnabled?: boolean;
  webFetchToolsEnabled?: boolean;
  deepResearchEnabled?: boolean;
  mcpEnabledForChat?: boolean;
  mcpChatServerIds?: string[];
  permissionMode?: ThreadPermissionMode;
  /** Full access granted to this chat. Not a store field: the store reads and writes it itself. */
  fullAccess?: boolean;
  ragEnabled?: boolean;
  ragSource?: RagSource;
  ragMode?: RagMode;
  ragTopK?: number;
  ragAutoInject?: RagAutoInject;
  ragAutoInjectMinScore?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  minPMode?: MinPMode;
  repetitionPenalty?: number;
  presencePenalty?: number;
  /** null is the cleared pin, and is the only thread-scoped value that is not undefined. */
  seed?: number | null;
  systemPrompt?: string;
  systemVariables?: string;
  /** "Auto-compact at" for this chat; null follows the default. Written on its own, never in a snapshot. */
  autoCompactPercent?: number | null;
}

export const THREAD_SCOPED_PARAM_KEYS = [
  "temperature",
  "topP",
  "topK",
  "minP",
  "minPMode",
  "repetitionPenalty",
  "presencePenalty",
  "seed",
  "systemPrompt",
  "systemVariables",
] as const satisfies readonly (keyof ThreadScopedSettings)[];

export type ThreadScopedParamKey = (typeof THREAD_SCOPED_PARAM_KEYS)[number];

const THREAD_SCOPED_PARAM_KEY_SET: ReadonlySet<string> = new Set(
  THREAD_SCOPED_PARAM_KEYS,
);

export function isThreadScopedParamKey(
  key: string,
): key is ThreadScopedParamKey {
  return THREAD_SCOPED_PARAM_KEY_SET.has(key);
}

const THREAD_SCOPED_BOOLEAN_KEYS = [
  "codexFastMode",
  "reasoningEnabled",
  "toolsEnabled",
  "codeToolsEnabled",
  "webFetchToolsEnabled",
  "deepResearchEnabled",
  "mcpEnabledForChat",
  "ragEnabled",
] as const satisfies readonly (keyof ThreadScopedSettings)[];

const THREAD_SCOPED_ENUM_VALUES = {
  minPMode: ["server-default", "custom"],
  reasoningEffort: ["none", "minimal", "low", "medium", "high", "max", "xhigh"],
  permissionMode: ["ask", "auto", "off"],
  ragMode: ["hybrid", "lexical", "dense"],
  ragAutoInject: ["auto", "on", "off"],
} as const satisfies Partial<
  Record<keyof ThreadScopedSettings, readonly string[]>
>;

// Bounds match the ge/le PATCH /api/chat/threads/{id} enforces.
const THREAD_SCOPED_NUMBER_BOUNDS = {
  ragTopK: { min: 1, max: 50, integer: true },
  ragAutoInjectMinScore: { min: 0, max: 1, integer: false },
  temperature: { min: 0, max: 2, integer: false },
  topP: { min: 0, max: 1, integer: false },
  // -1 disables top-k and is what default.yaml resolves to, so the floor is -1, not 0.
  topK: { min: -1, max: 100, integer: true },
  minP: { min: 0, max: 1, integer: false },
  repetitionPenalty: { min: 1, max: 2, integer: false },
  presencePenalty: { min: 0, max: 2, integer: false },
  seed: { min: 0, max: MAX_SAMPLING_SEED, integer: true },
} as const satisfies Partial<
  Record<
    keyof ThreadScopedSettings,
    { min: number; max: number; integer: boolean }
  >
>;

const AUTO_COMPACT_PERCENT_BOUNDS = { min: 10, max: 100, integer: true } as const;

// Not length-capped: truncating a prompt would silently change what the chat runs with.
const THREAD_SCOPED_STRING_KEYS = [
  "systemPrompt",
  "systemVariables",
] as const satisfies readonly (keyof ThreadScopedSettings)[];

export const THREAD_SCOPED_SETTING_KEYS = [
  "mcpChatServerIds",
  ...THREAD_SCOPED_STRING_KEYS,
  ...THREAD_SCOPED_BOOLEAN_KEYS,
  ...(Object.keys(
    THREAD_SCOPED_ENUM_VALUES,
  ) as (keyof typeof THREAD_SCOPED_ENUM_VALUES)[]),
  ...(Object.keys(
    THREAD_SCOPED_NUMBER_BOUNDS,
  ) as (keyof typeof THREAD_SCOPED_NUMBER_BOUNDS)[]),
  "ragSource",
] as const satisfies readonly (keyof ThreadScopedSettings)[];

export type ThreadScopedSettingKey =
  (typeof THREAD_SCOPED_SETTING_KEYS)[number];

const THREAD_SCOPED_SETTING_KEY_SET: ReadonlySet<string> = new Set(
  THREAD_SCOPED_SETTING_KEYS,
);

export function isThreadScopedSettingKey(
  key: string,
): key is ThreadScopedSettingKey {
  return THREAD_SCOPED_SETTING_KEY_SET.has(key);
}

// Not stored globally: it would turn one chat's permission level into every browser's default.
const THREAD_DERIVED_SETTING_KEYS: ReadonlySet<string> = new Set([
  "confirmToolCalls",
]);

export function isThreadOwnedSettingKey(key: string): boolean {
  return (
    THREAD_SCOPED_SETTING_KEY_SET.has(key) ||
    isThreadSamplingEditMarker(key) ||
    THREAD_DERIVED_SETTING_KEYS.has(key)
  );
}

// Derived from permissionMode, so they must travel with it (codeToolsOn reads the last).
const PERMISSION_MIRROR_KEYS = [
  "confirmToolCalls",
  "bypassPermissions",
  "chatFullAccessPreviousMode",
  "codeToolsDeclinedUnderFullAccess",
] as const;

/** `live` with `own`'s thread-scoped settings and permission mirrors; the model fields stay live. */
export function withRunThreadScopedSettings<T extends { params: object }>(
  live: T,
  own: T,
): T {
  const source = own as unknown as Record<string, unknown>;
  const ownParams = own.params as Record<string, unknown>;
  const params: Record<string, unknown> = { ...live.params };
  const next: Record<string, unknown> = { ...live, params };
  for (const key of THREAD_SCOPED_SETTING_KEYS) {
    if (isThreadScopedParamKey(key)) params[key] = ownParams[key];
    else next[key] = source[key];
  }
  for (const key of PERMISSION_MIRROR_KEYS) next[key] = source[key];
  // Kept outside the snapshot keys, so the run carries the sending chat's own Auto-compact explicitly.
  for (const key of ["chatAutoCompactPercent", "chatAutoCompactThreadId"]) {
    if (key in source) next[key] = source[key];
  }
  return next as T;
}

// The patch model is extra="forbid", so one bad field would 400 the whole write.
export function sanitizeThreadScopedSettings(
  value: unknown,
): ThreadScopedSettings {
  const settings: ThreadScopedSettings = {};
  if (!isRecord(value)) return settings;
  const target = settings as Record<string, unknown>;
  for (const key of THREAD_SCOPED_BOOLEAN_KEYS) {
    if (typeof value[key] === "boolean") target[key] = value[key];
  }
  for (const key of samplingEditMarkerKeys) {
    if (typeof value[key] === "boolean") target[key] = value[key];
  }
  for (const [key, allowed] of Object.entries(THREAD_SCOPED_ENUM_VALUES)) {
    const candidate = value[key];
    if (
      typeof candidate === "string" &&
      (allowed as readonly string[]).includes(candidate)
    ) {
      target[key] = candidate;
    }
  }
  for (const [key, bounds] of Object.entries(THREAD_SCOPED_NUMBER_BOUNDS)) {
    const sanitized = sanitizeBoundedNumber(value[key], bounds);
    if (sanitized !== undefined) target[key] = sanitized;
  }
  for (const key of THREAD_SCOPED_STRING_KEYS) {
    if (typeof value[key] === "string") target[key] = value[key];
  }
  if (Array.isArray(value.mcpChatServerIds)) {
    settings.mcpChatServerIds = boundedMcpServerIds(value.mcpChatServerIds);
  }
  if (value.seed === null) settings.seed = null;
  if (value.autoCompactPercent === null) settings.autoCompactPercent = null;
  else {
    const percent = sanitizeBoundedNumber(value.autoCompactPercent, AUTO_COMPACT_PERCENT_BOUNDS);
    if (percent !== undefined) settings.autoCompactPercent = percent;
  }
  if (typeof value.fullAccess === "boolean") settings.fullAccess = value.fullAccess;
  const ragSource = sanitizeRagSource(value.ragSource);
  if (ragSource) settings.ragSource = ragSource;
  return settings;
}

export function hasThreadScopedSettings(
  settings: ThreadScopedSettings | null | undefined,
): boolean {
  if (!settings) return false;
  return (
    THREAD_SCOPED_SETTING_KEYS.some((key) => settings[key] !== undefined) ||
    samplingEditMarkerKeys.some((key) => settings[key] !== undefined)
  );
}

export function normalizeSavedThreadScopedSettings(
  value: unknown,
): ThreadScopedSettings {
  return normalizeSavedMinP(sanitizeThreadScopedSettings(value));
}
