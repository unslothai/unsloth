// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const REASONING_PREFIX_WARN_TOKENS = 8000;

export type ReasoningPrefixGroups = Readonly<Record<string, number>>;

export type ReasoningOption = { enabled: boolean; effort: string };

export function reasoningOptionKey(
  option: ReasoningOption,
  groups?: ReasoningPrefixGroups | null,
): string {
  if (!option.enabled) return "off";
  return groups && "on" in groups ? "on" : option.effort;
}

export function reasoningChangeRewritesPrefix(
  groups: ReasoningPrefixGroups | null | undefined,
  from: ReasoningOption,
  to: ReasoningOption,
): boolean {
  if (!groups) return false;
  const a = groups[reasoningOptionKey(from, groups)];
  const b = groups[reasoningOptionKey(to, groups)];
  return typeof a === "number" && typeof b === "number" && a !== b;
}

export function shouldWarnReasoningChange(
  groups: ReasoningPrefixGroups | null | undefined,
  from: ReasoningOption,
  to: ReasoningOption,
  chatTokens: number | null | undefined,
): boolean {
  return (
    (chatTokens ?? 0) >= REASONING_PREFIX_WARN_TOKENS &&
    reasoningChangeRewritesPrefix(groups, from, to)
  );
}

export type ReasoningReplyUsage = {
  reasoningKey?: string;
  reasoningCacheRef?: string;
  contextTokens?: number;
  totalTokens?: number;
};

/** Compare against the request that produced the last reply. The context meter
 * is recounted when settings change, so it cannot tell us what ran. */
export function reasoningPrefixNotice(
  groups: ReasoningPrefixGroups | null | undefined,
  usage: ReasoningReplyUsage | undefined,
  next: ReasoningOption,
  defaultEffort: string | null,
) {
  const tokens = usage?.contextTokens ?? usage?.totalTokens;
  if (
    !groups ||
    typeof usage?.reasoningKey !== "string" ||
    !tokens ||
    !Number.isSafeInteger(tokens)
  ) {
    return null;
  }

  // contextUsageReasoningKey stores [enabled, effort, preserveThinking].
  // An effort-only request can omit the level and use the launch default.
  let fields: unknown;
  try {
    fields = JSON.parse(usage.reasoningKey);
  } catch {
    return null;
  }
  if (!Array.isArray(fields) || fields.length !== 3) return null;
  const [enabled, effort] = fields;
  if (enabled !== null && typeof enabled !== "boolean") return null;
  if (effort !== null && typeof effort !== "string") return null;
  if (enabled === null && "on" in groups) return null;
  const previous = {
    enabled: enabled !== false,
    effort: effort ?? (enabled === null ? defaultEffort : null) ?? "",
  };
  if (!shouldWarnReasoningChange(groups, previous, next, tokens)) return null;
  const reference = usage.reasoningCacheRef;
  return {
    from: reasoningOptionKey(previous, groups),
    to: reasoningOptionKey(next, groups),
    tokens,
    reference:
      typeof reference === "string" && /^[a-f0-9]{64}$/.test(reference)
        ? reference
        : null,
  };
}
