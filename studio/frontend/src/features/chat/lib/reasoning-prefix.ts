// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Below this many tokens a full re-prefill is quick enough not to ask about. */
export const REASONING_PREFIX_WARN_TOKENS = 8000;

export type ReasoningPrefixGroups = Readonly<Record<string, number>>;

export type ReasoningOption = { enabled: boolean; effort: string };

/** The backend keys options as "off", the effort level, or "on" for a plain on/off switch. */
export function reasoningOptionKey(
  option: ReasoningOption,
  groups?: ReasoningPrefixGroups | null,
): string {
  if (!option.enabled) return "off";
  return groups && "on" in groups ? "on" : option.effort;
}

/** Whether moving from one option to the other rewrites the prompt's opening. */
export function reasoningChangeRewritesPrefix(
  groups: ReasoningPrefixGroups | null | undefined,
  from: ReasoningOption,
  to: ReasoningOption,
): boolean {
  if (!groups) return false;
  const a = groups[reasoningOptionKey(from, groups)];
  const b = groups[reasoningOptionKey(to, groups)];
  return a !== undefined && b !== undefined && a !== b;
}

export function shouldConfirmReasoningChange(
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
