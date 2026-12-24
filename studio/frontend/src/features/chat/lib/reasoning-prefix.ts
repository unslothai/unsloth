// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { estimatePartsTokens } from "../utils/estimate-chat-tokens.ts";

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

/** About how many tokens a Preserve thinking switch re-reads: everything from
 * the first past thought on, plus or minus the thoughts themselves. */
export function preserveSwitchTokens(
  groups: ReasoningPrefixGroups,
  messages: readonly ReplyMessage[],
  chatTokens: number,
  preserve: boolean,
): number {
  const always = groups.preserve_on !== groups.preserve_off;
  const withTools = groups.preserve_tools_on !== groups.preserve_tools_off;
  let start: number | null = null;
  let thoughts = 0;
  // Turning it on keeps the last reply as generated. Turning it off drops its thought too.
  for (const [index, message] of messages.entries()) {
    if (preserve && index === messages.length - 1) break;
    if (message.role !== "assistant") continue;
    const parts = message.content as readonly { type?: unknown }[];
    const calledTool = parts.some((part) => part.type === "tool-call");
    if (!(calledTool ? withTools : always)) continue;
    // Gemma 4 never replays the thought after the last tool call. The last reply still has it cached.
    const replayed =
      always || index === messages.length - 1
        ? parts
        : parts.slice(0, parts.map((part) => part.type).lastIndexOf("tool-call"));
    const thought = estimatePartsTokens(
      replayed.filter((part) => part.type === "reasoning"),
    );
    if (thought === 0) continue;
    thoughts += thought;
    if (start !== null) continue;
    const usage = message.metadata?.custom?.contextUsage as
      | ReasoningReplyUsage
      | undefined;
    const prompt = usage?.promptTokens;
    if (typeof prompt !== "number") {
      // Imported and stopped replies report no usage. Past thoughts are cached
      // only while Preserve thinking is on.
      const cached = messages.slice(index).flatMap((later, i, rest) =>
        (later.content as readonly { type?: unknown }[]).filter(
          (part) =>
            !preserve || i === rest.length - 1 || part.type !== "reasoning",
        ),
      );
      start = Math.max(0, chatTokens - estimatePartsTokens(cached));
      continue;
    }
    // After a tool call the prompt already holds this reply's earlier passes.
    const total = usage?.contextTokens ?? usage?.totalTokens ?? prompt;
    start = calledTool
      ? Math.max(0, Math.min(prompt, total - estimatePartsTokens(parts)))
      : prompt;
  }
  if (start === null) return 0;
  return Math.max(0, chatTokens - start + (preserve ? thoughts : -thoughts));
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
