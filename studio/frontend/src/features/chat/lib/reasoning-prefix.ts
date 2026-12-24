// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { replayedPartChars } from "../utils/estimate-chat-tokens.ts";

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

type ReplyMessage = {
  role: string;
  content: readonly unknown[];
  attachments?: readonly { content?: readonly unknown[] }[];
};

/** About how many tokens a Preserve thinking switch re-reads. The text after the
 * first thought it adds or drops, as a share of the cached text, scales the chat's
 * current size. Older replies' own counts are wrong after a compaction and missing
 * on imported or stopped replies. */
export function preserveSwitchTokens(
  groups: ReasoningPrefixGroups,
  messages: readonly ReplyMessage[],
  chatTokens: number,
  preserve: boolean,
): number {
  const always = groups.preserve_on !== groups.preserve_off;
  const withTools = groups.preserve_tools_on !== groups.preserve_tools_off;
  let cached = 0;
  let reread = 0;
  let rewriting = false;
  for (const [index, message] of messages.entries()) {
    const isLast = index === messages.length - 1;
    const parts = [
      ...(message.attachments ?? []).flatMap(({ content }) => content ?? []),
      ...message.content,
    ] as { type?: unknown }[];
    const lastTool = parts.map((part) => part.type).lastIndexOf("tool-call");
    for (const [at, part] of parts.entries()) {
      const chars = replayedPartChars(part);
      if (chars === 0) continue;
      if (part.type !== "reasoning") {
        cached += chars;
        if (rewriting) reread += chars;
        continue;
      }
      // Gemma 4 keeps only the thoughts that led to a tool call.
      const switched = lastTool < 0 ? always : withTools && (always || at < lastTool);
      // The last reply still has its thought cached as generated.
      if (isLast || (switched && !preserve)) cached += chars;
      if (switched && !(preserve && isLast)) rewriting = true;
      if (rewriting && switched && preserve) reread += chars;
    }
  }
  return cached === 0 ? 0 : Math.round((chatTokens * reread) / cached);
}

/** A stopped reply keeps the settings it ran with but no token count, so the
 * context meter stands in for the chat's size. */
export function stoppedReplyUsage(
  reasoningKey: unknown,
  meter: number | undefined,
): ReasoningReplyUsage | undefined {
  return typeof reasoningKey === "string"
    ? { reasoningKey, totalTokens: meter }
    : undefined;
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
  const preserveChanged =
    !whole &&
    typeof preserve === "boolean" &&
    typeof next.preserve === "boolean" &&
    preserve !== next.preserve;
  const reprocessed = whole
    ? tokens
    : preserveChanged
      ? preserveSwitchTokens(groups, messages, tokens, next.preserve === true)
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
