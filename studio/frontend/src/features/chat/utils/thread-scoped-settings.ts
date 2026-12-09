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
  SandboxLevel,
} from "../stores/chat-runtime-store";
import { MAX_SAMPLING_SEED, type MinPMode } from "../types/runtime.ts";
import {
  isRecord,
  sanitizeBoundedNumber,
  sanitizeRagSource,
} from "./mirrored-chat-settings.ts";

/** Never "full": a chat's Full access is the separate `fullAccess` flag. */
export type ThreadPermissionMode = Exclude<PermissionMode, "full">;

export const MAX_SKILL_OVERRIDES = 2_000;
const SKILL_OVERRIDE_NAME_PATTERN = /^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$/;
const WINDOWS_RESERVED_SKILL_STEMS = new Set([
  "con",
  "prn",
  "aux",
  "nul",
  "conin$",
  "conout$",
  ...Array.from({ length: 9 }, (_, i) => `com${i + 1}`),
  ...Array.from({ length: 9 }, (_, i) => `lpt${i + 1}`),
  "com\u00b9",
  "com\u00b2",
  "com\u00b3",
  "lpt\u00b9",
  "lpt\u00b2",
  "lpt\u00b3",
]);

export function isValidSkillOverrideName(name: string): boolean {
  return (
    SKILL_OVERRIDE_NAME_PATTERN.test(name) &&
    !name.includes("--") &&
    !WINDOWS_RESERVED_SKILL_STEMS.has(name.toLowerCase())
  );
}

function sanitizeSkillOverrides(
  value: unknown,
): Record<string, boolean> | undefined {
  if (!isRecord(value)) return undefined;
  const cleaned: Record<string, boolean> = {};
  let count = 0;
  for (const [name, enabled] of Object.entries(value)) {
    if (typeof enabled !== "boolean" || !isValidSkillOverrideName(name)) {
      continue;
    }
    cleaned[name] = enabled;
    count += 1;
    if (count >= MAX_SKILL_OVERRIDES) break;
  }
  return cleaned;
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
  reasoningEnabled?: boolean;
  reasoningEffort?: ReasoningEffort;
  preserveThinking?: boolean;
  fastMode?: boolean;
  toolsEnabled?: boolean;
  codeToolsEnabled?: boolean;
  imageToolsEnabled?: boolean;
  webFetchToolsEnabled?: boolean;
  deepResearchEnabled?: boolean;
  mcpEnabledForChat?: boolean;
  permissionMode?: ThreadPermissionMode;
  /** Full access granted to this chat. Not a store field: the store reads and writes it itself. */
  fullAccess?: boolean;
  sandboxLevel?: SandboxLevel;
  /** null means unset (follows whether any skill is enabled); undefined inherits global default. */
  skillsOn?: boolean | null;
  skillOverrides?: Record<string, boolean>;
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
}

export const THREAD_SCOPED_PARAM_KEYS = [
  "temperature",
  "topP",
  "topK",
  "minP",
  "minPMode",
  "repetitionPenalty",
  "presencePenalty",
  "fastMode",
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
  "reasoningEnabled",
  "preserveThinking",
  "fastMode",
  "toolsEnabled",
  "codeToolsEnabled",
  "imageToolsEnabled",
  "webFetchToolsEnabled",
  "deepResearchEnabled",
  "mcpEnabledForChat",
  "ragEnabled",
] as const satisfies readonly (keyof ThreadScopedSettings)[];

const THREAD_SCOPED_ENUM_VALUES = {
  minPMode: ["server-default", "custom"],
  reasoningEffort: ["none", "minimal", "low", "medium", "high", "max", "xhigh"],
  permissionMode: ["ask", "auto", "off"],
  sandboxLevel: ["high", "low"],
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

// Not length-capped: truncating a prompt would silently change what the chat runs with.
const THREAD_SCOPED_STRING_KEYS = [
  "systemPrompt",
  "systemVariables",
] as const satisfies readonly (keyof ThreadScopedSettings)[];

export const THREAD_SCOPED_SETTING_KEYS = [
  ...THREAD_SCOPED_STRING_KEYS,
  ...THREAD_SCOPED_BOOLEAN_KEYS,
  ...(Object.keys(
    THREAD_SCOPED_ENUM_VALUES,
  ) as (keyof typeof THREAD_SCOPED_ENUM_VALUES)[]),
  ...(Object.keys(
    THREAD_SCOPED_NUMBER_BOUNDS,
  ) as (keyof typeof THREAD_SCOPED_NUMBER_BOUNDS)[]),
  "ragSource",
  "skillsOn",
  "skillOverrides",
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
    else if (key === "skillOverrides") {
      const raw = source[key];
      next[key] = isRecord(raw) ? { ...raw } : raw;
    } else next[key] = source[key];
  }
  for (const key of PERMISSION_MIRROR_KEYS) next[key] = source[key];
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
  if (value.seed === null) settings.seed = null;
  if (typeof value.fullAccess === "boolean") settings.fullAccess = value.fullAccess;
  if (typeof value.skillsOn === "boolean" || value.skillsOn === null) {
    settings.skillsOn = value.skillsOn;
  }
  const skillOverrides = sanitizeSkillOverrides(value.skillOverrides);
  if (skillOverrides !== undefined) {
    settings.skillOverrides = skillOverrides;
  }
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

/** The run's own chat state if another chat was opened during the send's preflight awaits; null if it never settled. */
export function runStateAfterPreflight<
  T extends { activeThreadId: string | null; threadScopedSettingsPending: boolean },
>(live: T, beforePreflight: T, runThreadId: string | null | undefined): T | null {
  if (
    !runThreadId ||
    live.activeThreadId === runThreadId ||
    beforePreflight.activeThreadId !== runThreadId
  ) {
    return live;
  }
  return beforePreflight.threadScopedSettingsPending ? null : beforePreflight;
}

const stateAtSendByThread = new Map<string, unknown>();

/** The store as the user sent, taken before the send's history write: a chat opened during that write refills the store. */
export function rememberStateAtSend(threadId: string | null | undefined, state: unknown): void {
  if (threadId) stateAtSendByThread.set(threadId, state);
}

export function takeStateAtSend<S>(threadId: string | null | undefined): S | undefined {
  if (!threadId) return undefined;
  const state = stateAtSendByThread.get(threadId) as S | undefined;
  stateAtSendByThread.delete(threadId);
  return state;
}
