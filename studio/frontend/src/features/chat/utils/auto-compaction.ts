// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * Local GGUF, MLX, NPU and managed engine auto-compaction is on or off only; the server chooses how it
 * compacts (UNSLOTH_CONTEXT_POLICY, default "checkpoint"), except that character chats ask for rolling.
 */

export const DEFAULT_AUTO_COMPACT_ENABLED = true;

export function ggufCompactionRequestFields(options: {
  isGguf: boolean;
  isMlx?: boolean;
  isManagedEngine?: boolean;
  isNpu?: boolean;
  autoCompactEnabled: boolean;
  // /compact: asked for by the user, so it applies with auto-compaction off too
  compactNow?: boolean;
  // Character chats: rolling, since a checkpoint would turn old roleplay lines into standing instructions.
  rolling?: boolean;
  /** "Auto-compact at"; undefined keeps the server's window-minus-reply trigger. */
  percent?: number;
}): {
  context_overflow?: "error" | "truncate_oldest";
  context_policy?: "rolling";
  compact_context?: true;
  compaction_percent?: number;
} {
  if (
    !options.isGguf &&
    !options.isMlx &&
    !options.isManagedEngine &&
    !options.isNpu
  ) {
    return {};
  }
  const percent = normalizeAutoCompactPercent(options.percent);
  const share = percent !== undefined ? { compaction_percent: percent } : {};
  if (options.compactNow) {
    return { context_overflow: "truncate_oldest", compact_context: true, ...share };
  }
  if (!options.autoCompactEnabled) {
    // explicit error avoids the UNSLOTH_CONTEXT_OVERFLOW fallback, which may compact
    return { context_overflow: "error" };
  }
  if (options.rolling) {
    return { context_overflow: "truncate_oldest", context_policy: "rolling", ...share };
  }
  // omit context_policy so the server applies UNSLOTH_CONTEXT_POLICY
  return { context_overflow: "truncate_oldest", ...share };
}

// leaves 25% of the window free, matching _EXTERNAL_COMPACTION_HEADROOM for self-hosted servers
const API_COMPACTION_HEADROOM = 0.25;
// request schema ceiling for compaction_threshold
const API_COMPACTION_THRESHOLD_MAX = 2_000_000;

/** Bounds of a connection's "Auto-compact after" setting, matching the backend's. */
export const AUTO_COMPACT_TOKENS_MIN = 1_000;
// No widely used model has a window past 1M; the request schema itself allows more.
export const AUTO_COMPACT_TOKENS_MAX = 1_200_000;

export function normalizeAutoCompactTokens(value: unknown): number | undefined {
  if (
    typeof value !== "number" ||
    !Number.isSafeInteger(value) ||
    value < AUTO_COMPACT_TOKENS_MIN
  ) {
    return undefined;
  }
  // Older saves may exceed the ceiling.
  return Math.min(value, AUTO_COMPACT_TOKENS_MAX);
}

export const AUTO_COMPACT_PERCENT_MIN = 10;
export const AUTO_COMPACT_PERCENT_MAX = 100;
export const AUTO_COMPACT_PERCENT_STEP = 5;
export const AUTO_COMPACT_PERCENT_DEFAULT = (1 - API_COMPACTION_HEADROOM) * 100;

export function normalizeAutoCompactPercent(value: unknown): number | undefined {
  return typeof value === "number" &&
    Number.isInteger(value) &&
    value >= AUTO_COMPACT_PERCENT_MIN &&
    value <= AUTO_COMPACT_PERCENT_MAX
    ? value
    : undefined;
}

/** The backend never lets the prompt past this share, so the reply keeps room (MAX_PROMPT_SHARE_PERCENT). */
export const AUTO_COMPACT_PROMPT_SHARE_MAX = 90;

/** Presets offered next to the slider; Auto (undefined) comes first. */
export const AUTO_COMPACT_PERCENT_PRESETS = [90, 75, 50] as const;

/** The first set percent among a chat's own, its connection's and the default; undefined is Auto. */
export function effectiveAutoCompactPercent(
  ...candidates: (number | null | undefined)[]
): number | undefined {
  for (const candidate of candidates) {
    const percent = normalizeAutoCompactPercent(candidate);
    if (percent !== undefined) return percent;
  }
  return undefined;
}

/** The chat's own value when the store holds `threadId`'s (or the draft it became). */
export function chatAutoCompactPercent(
  state: {
    chatAutoCompactPercent: number | null;
    chatAutoCompactThreadId: string | null;
    activeThreadId: string | null;
  },
  threadId: string | null | undefined,
): number | null {
  const owner = state.chatAutoCompactThreadId;
  const target = threadId ?? null;
  const own = owner === target || (owner === null && target === state.activeThreadId);
  return own ? state.chatAutoCompactPercent : null;
}

/** The default the popover saved for `model` with "Use for this model". */
export function modelAutoCompactPercent(
  state: { autoCompactPercentByModel?: Record<string, number> },
  model: string | null | undefined,
): number | undefined {
  // A stored 0 is a cleared default.
  return model
    ? normalizeAutoCompactPercent(state.autoCompactPercentByModel?.[model])
    : undefined;
}

/** A local chat's percent: its own, its model's, else the default; undefined is the server's Auto. */
export function localAutoCompactPercent(
  state: Parameters<typeof chatAutoCompactPercent>[0] & {
    autoCompactPercent: number;
    autoCompactPercentByModel?: Record<string, number>;
    params: { checkpoint?: string | null };
  },
  threadId: string | null | undefined,
): number | undefined {
  return effectiveAutoCompactPercent(
    chatAutoCompactPercent(state, threadId),
    modelAutoCompactPercent(state, state.params.checkpoint),
    state.autoCompactPercent,
  );
}

/** Prompt tokens at which a chat compacts: the backend's prompt_trigger. */
export function promptTriggerTokens(window: number, percent: number): number {
  return Math.max(
    1,
    Math.floor((window * Math.min(percent, AUTO_COMPACT_PROMPT_SHARE_MAX)) / 100),
  );
}

/** Where a local chat compacts: the percent, else the server's prompt_budget(window, max_tokens). */
export function localCompactionTrigger(options: {
  contextLength: number | null | undefined;
  maxTokens?: number | null;
  percent?: number;
}): number | null {
  const window = options.contextLength;
  if (!window || window <= 1) return null;
  if (options.percent !== undefined) return promptTriggerTokens(window, options.percent);
  const requested =
    options.maxTokens && options.maxTokens > 0 ? options.maxTokens : window;
  return window - Math.min(requested, Math.max(1, Math.floor(window / 4)));
}

export function normalizeAutoCompactPercentByModel(
  value: unknown,
): Record<string, number> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return undefined;
  }
  const limits: Record<string, number> = {};
  for (const [model, percent] of Object.entries(value)) {
    const normalized = normalizeAutoCompactPercent(percent);
    if (model.trim() && normalized !== undefined) limits[model.trim()] = normalized;
  }
  return Object.keys(limits).length > 0 ? limits : undefined;
}

export function autoCompactPercentForModel(
  provider:
    | {
        autoCompactPercent?: number;
        autoCompactPercentByModel?: Record<string, number>;
      }
    | null
    | undefined,
  modelId: string | null | undefined,
): number | undefined {
  const own =
    modelId == null ? undefined : provider?.autoCompactPercentByModel?.[modelId];
  return own ?? provider?.autoCompactPercent;
}

export function parseAutoCompactPercent(input: string): number | null {
  const trimmed = input.trim().replace(/[%\s]/g, "");
  if (!trimmed) return null;
  const value = /^\d+$/.test(trimmed) ? Number(trimmed) : Number.NaN;
  if (!(value >= AUTO_COMPACT_PERCENT_MIN && value <= AUTO_COMPACT_PERCENT_MAX)) {
    throw new Error(
      `Auto-compact at must be a whole percent from ${AUTO_COMPACT_PERCENT_MIN}% to ${AUTO_COMPACT_PERCENT_MAX}%.`,
    );
  }
  return value;
}

export function formatAutoCompactPercent(percent: number): string {
  return `${percent}%`;
}

export function parseAutoCompactPercentByModel(
  drafts: Record<string, string>,
  models: readonly string[],
): Record<string, number> {
  const limits: Record<string, number> = {};
  for (const model of models) {
    let value: number | null;
    try {
      value = parseAutoCompactPercent(drafts[model] ?? "");
    } catch (error) {
      throw new Error(`${model}: ${(error as Error).message}`);
    }
    if (value !== null) limits[model] = value;
  }
  return limits;
}

/** Unset is "summary"; "rolling" and "checkpoint" drop whole turns into the archive, no summary call. */
export type ProviderCompactionMode = "summary" | "rolling" | "checkpoint";

export function normalizeCompactionMode(
  value: unknown,
): ProviderCompactionMode | undefined {
  return value === "summary" || value === "rolling" || value === "checkpoint"
    ? value
    : undefined;
}

/** Blank clears the setting; anything else must be a whole number of tokens in range. */
export function parseAutoCompactTokens(input: string): number | null {
  const trimmed = input.trim().replace(/[,_\s]/g, "");
  if (!trimmed) return null;
  if (!/^\d+$/.test(trimmed)) {
    throw new Error("Auto-compact after must be a whole number of tokens.");
  }
  const value = Number(trimmed);
  if (value < AUTO_COMPACT_TOKENS_MIN || value > AUTO_COMPACT_TOKENS_MAX) {
    throw new Error(
      `Auto-compact after must be between ${AUTO_COMPACT_TOKENS_MIN.toLocaleString()} and ${AUTO_COMPACT_TOKENS_MAX.toLocaleString()} tokens.`,
    );
  }
  return value;
}

function requestedCompactionThreshold(
  contextLength: number | null | undefined,
  autoCompactTokens: number | null | undefined,
  autoCompactPercent?: number | null,
): { threshold: number; uncapped: boolean } | null {
  const window = contextLength && contextLength > 0 ? contextLength : null;
  const percent = normalizeAutoCompactPercent(autoCompactPercent);
  if (percent !== undefined) {
    // No catalogued window: compaction_percent lets the backend apply it to the served one.
    return window
      ? { threshold: promptTriggerTokens(window, percent), uncapped: true }
      : null;
  }
  const override = normalizeAutoCompactTokens(autoCompactTokens);
  if (override !== undefined) {
    return { threshold: window ? Math.min(override, window) : override, uncapped: true };
  }
  if (!window) return null;
  return {
    threshold: Math.min(
      API_COMPACTION_THRESHOLD_MAX,
      Math.floor(window * (1 - API_COMPACTION_HEADROOM)),
    ),
    uncapped: false,
  };
}

export function cloudCompactionTrigger(options: {
  contextLength: number | null | undefined;
  autoCompactTokens?: number | null;
  autoCompactPercent?: number | null;
}): number | null {
  return (
    requestedCompactionThreshold(
      options.contextLength,
      options.autoCompactTokens,
      options.autoCompactPercent,
    )?.threshold ?? null
  );
}

export function apiCompactionRequestFields(options: {
  autoCompactEnabled: boolean;
  contextLength: number | null | undefined;
  /** Pre-percent setting; the percent wins. */
  autoCompactTokens?: number | null;
  autoCompactPercent?: number | null;
  compactionMode?: ProviderCompactionMode | null;
  // /compact: asked for by the user, so it applies with auto-compaction off too
  compactNow?: boolean;
}): {
  context_overflow?: "truncate_oldest";
  compaction_threshold?: number;
  compaction_uncapped?: true;
  compaction_percent?: number;
  context_window?: number;
  compact_context?: true;
  compaction_mode?: "rolling" | "checkpoint";
} {
  const { autoCompactEnabled, contextLength, compactNow } = options;
  const mode = options.compactionMode;
  const evict =
    mode === "rolling" || mode === "checkpoint" ? { compaction_mode: mode } : {};
  // Still sent with auto-compact off: the backend replays a /compact epoch only for "checkpoint".
  if (!autoCompactEnabled && !compactNow) return evict;
  const requested = requestedCompactionThreshold(
    contextLength,
    options.autoCompactTokens,
    options.autoCompactPercent,
  );
  const percent = normalizeAutoCompactPercent(options.autoCompactPercent);
  return {
    context_overflow: "truncate_oldest",
    ...(percent !== undefined ? { compaction_percent: percent } : {}),
    // without a catalogued window, the backend reads the self-hosted server's reported window
    ...(requested ? { compaction_threshold: requested.threshold } : {}),
    ...(requested?.uncapped ? { compaction_uncapped: true as const } : {}),
    ...(contextLength && contextLength > 0 ? { context_window: contextLength } : {}),
    ...(compactNow ? { compact_context: true as const } : {}),
    ...evict,
  };
}
