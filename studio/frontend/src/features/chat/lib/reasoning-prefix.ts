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
  promptTokens?: number;
  reasoningCacheRef?: string;
  contextTokens?: number;
  totalTokens?: number;
};

type ReplyMessage = {
  role: string;
  content: readonly unknown[];
  metadata?: { custom?: Record<string, unknown> };
};

/** Tokens from the first replayed thought on, which Preserve thinking rewrites.
 * The last reply is not counted: its thought was generated, not replayed. */
export function replayedThoughtTokens(
  messages: readonly ReplyMessage[],
  chatTokens: number,
): number {
  for (const message of messages.slice(0, -1)) {
    if (message.role !== "assistant") continue;
    const thought = message.content.some((part) => {
      const { type, text } = part as { type?: unknown; text?: unknown };
      return type === "reasoning" && typeof text === "string" && text.trim();
    });
    if (!thought) continue;
    const usage = message.metadata?.custom?.contextUsage as
      | ReasoningReplyUsage
      | undefined;
    if (typeof usage?.promptTokens === "number") {
      return Math.max(0, chatTokens - usage.promptTokens);
    }
  }
  return 0;
}

/** Compare against the request that produced the last reply. The context meter
 * is recounted when settings change, so it cannot tell us what ran. */
export function reasoningPrefixNotice(
  groups: ReasoningPrefixGroups | null | undefined,
  usage: ReasoningReplyUsage | undefined,
  next: ReasoningOption & { preserve?: boolean },
  defaultEffort: string | null,
  messages: readonly ReplyMessage[] = [],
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
  const [enabled, effort, preserve] = fields;
  if (enabled !== null && typeof enabled !== "boolean") return null;
  if (effort !== null && typeof effort !== "string") return null;
  if (enabled === null && "on" in groups) return null;
  const previous = {
    enabled: enabled !== false,
    effort: effort ?? (enabled === null ? defaultEffort : null) ?? "",
  };
  const whole = shouldWarnReasoningChange(groups, previous, next, tokens);
  const preserveRewrites =
    !whole &&
    typeof preserve === "boolean" &&
    typeof next.preserve === "boolean" &&
    preserve !== next.preserve &&
    groups.preserve_on !== groups.preserve_off;
  const reprocessed = whole
    ? tokens
    : preserveRewrites
      ? replayedThoughtTokens(messages, tokens)
      : 0;
  if (reprocessed < REASONING_PREFIX_WARN_TOKENS) return null;
  const reference = usage.reasoningCacheRef;
  return {
    from: reasoningOptionKey(previous, groups),
    to: reasoningOptionKey(next, groups),
    preserve: typeof preserve === "boolean" ? preserve : null,
    whole,
    tokens: reprocessed,
    reference:
      typeof reference === "string" && /^[a-f0-9]{64}$/.test(reference)
        ? reference
        : null,
  };
}
