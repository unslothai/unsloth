// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReasoningEffortLevel } from "./model-catalog";
import { isThinkingLevel, type ThinkingLevel } from "./thinking-levels.ts";

/** Explicit connection contract, never inferred from a URL or a model name. */
export const CUSTOM_REASONING_STYLES = [
  "reasoning_effort",
  "reasoning",
  "thinking",
  "chat_template_kwargs.enable_thinking",
] as const;

export type CustomReasoningStyle = (typeof CUSTOM_REASONING_STYLES)[number];
/** Each level the user offers, with the value the server gets for it. */
export type CustomReasoningLevels = Partial<Record<ThinkingLevel, string>>;
export type CustomReasoningConfig = {
  enabled: boolean;
  style: CustomReasoningStyle;
  effort_levels?: CustomReasoningLevels;
};

export const MAX_LEVEL_VALUE = 64;

function normalizeLevels(value: unknown): CustomReasoningLevels | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const entries = Object.entries(value);
  const valid = entries.every(
    ([level, sent]) => isThinkingLevel(level) && typeof sent === "string" && sent !== "",
  );
  return valid && entries.length > 0 ? (value as CustomReasoningLevels) : undefined;
}

export function styleSendsEffort(style: CustomReasoningStyle): boolean {
  return style === "reasoning_effort" || style === "reasoning";
}

/** The form's draft as it is saved; throws when an API value is missing. */
export function customReasoningForSave(
  config: CustomReasoningConfig | null,
): CustomReasoningConfig | null {
  if (!config?.effort_levels) return config;
  const { effort_levels: levels, ...rest } = config;
  if (!styleSendsEffort(rest.style)) return rest;
  const trimmed = Object.entries(levels).map(([level, sent]) => [level, sent.trim()] as const);
  if (trimmed.some(([, sent]) => !sent)) {
    // The table is hidden while reasoning is off, so there is no field to fix.
    if (!rest.enabled) return rest;
    throw new Error("Enter an API value for each reasoning level.");
  }
  return { ...rest, effort_levels: Object.fromEntries(trimmed) };
}

export function normalizeCustomReasoningConfig(
  value: unknown,
): CustomReasoningConfig | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value))
    return undefined;
  const config = value as Record<string, unknown>;
  if (
    Object.keys(config).some(
      (key) => key !== "enabled" && key !== "style" && key !== "effort_levels",
    ) ||
    typeof config.enabled !== "boolean" ||
    !CUSTOM_REASONING_STYLES.includes(config.style as CustomReasoningStyle)
  ) {
    return undefined;
  }
  const levels = normalizeLevels(config.effort_levels);
  if (config.effort_levels != null && !levels) return undefined;
  return {
    enabled: config.enabled,
    style: config.style as CustomReasoningStyle,
    ...(levels ? { effort_levels: levels } : {}),
  };
}

/** Reasoning settings for a server the form recognised; only a new, untouched form is filled in. */
export function detectedReasoningConfig(
  current: CustomReasoningConfig | null,
  found: { style: string | null; reasoning: boolean },
  untouched: boolean,
): CustomReasoningConfig | null {
  if (!untouched) return current;
  const style = CUSTOM_REASONING_STYLES.find((known) => known === found.style);
  return found.reasoning ? { enabled: true, style: style ?? "reasoning_effort" } : null;
}

export function customSendsEffort(value: unknown): boolean {
  const config = normalizeCustomReasoningConfig(value);
  return config?.enabled === true && styleSendsEffort(config.style);
}

export function customReasoningRequestFields(
  value: unknown,
  enabled: boolean,
  effort: ReasoningEffortLevel,
): {
  reasoning_effort?: ReasoningEffortLevel;
  thinking?: { type: "enabled" | "disabled" };
} {
  const config = normalizeCustomReasoningConfig(value);
  if (!config?.enabled) return {};
  if (customSendsEffort(config)) {
    return { reasoning_effort: enabled ? effort : "none" };
  }
  return { thinking: { type: enabled ? "enabled" : "disabled" } };
}
