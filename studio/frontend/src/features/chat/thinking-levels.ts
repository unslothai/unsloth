// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Mirrors utils/reasoning_levels.py.
export const THINKING_LEVELS = [
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
] as const;
export type ThinkingLevel = (typeof THINKING_LEVELS)[number];

/** `levels` is empty when the model only turns thinking on or off. */
export type ModelThinking = {
  thinks: boolean;
  canTurnOff: boolean;
  levels: readonly ThinkingLevel[];
};

export function isThinkingLevel(value: unknown): value is ThinkingLevel {
  return (THINKING_LEVELS as readonly unknown[]).includes(value);
}

export function thinkingLevelsOf(offered: readonly string[]): ThinkingLevel[] {
  return THINKING_LEVELS.filter((level) => offered.includes(level));
}

/** Nearest offered level below, else the lowest: the composer's clamp. */
export function closestThinkingLevel(
  level: ThinkingLevel,
  offered: readonly ThinkingLevel[],
): ThinkingLevel {
  if (offered.length === 0 || offered.includes(level)) return level;
  if (level === "xhigh" && offered.includes("max")) return "max";
  const rank = THINKING_LEVELS.indexOf(level);
  const below = offered.filter(
    (choice) => THINKING_LEVELS.indexOf(choice) < rank,
  );
  return below.length > 0 ? below[below.length - 1] : offered[0];
}

export function thinkingLevelLabel(level: ThinkingLevel): string {
  return level === "xhigh"
    ? "Extra High"
    : level.charAt(0).toUpperCase() + level.slice(1);
}

export function modelThinking(caps: {
  supportsReasoning: boolean;
  reasoningAlwaysOn: boolean;
  reasoningStyle: string;
  reasoningEffortLevels: readonly string[];
}): ModelThinking {
  const effortOnly = caps.reasoningStyle === "reasoning_effort";
  return {
    thinks: caps.supportsReasoning,
    // Effort-only templates turn off only by naming "none" (scheduler._reasoning_fields).
    canTurnOff:
      caps.supportsReasoning &&
      !caps.reasoningAlwaysOn &&
      (!effortOnly || caps.reasoningEffortLevels.includes("none")),
    levels:
      caps.reasoningStyle === "enable_thinking"
        ? []
        : thinkingLevelsOf(caps.reasoningEffortLevels),
  };
}
