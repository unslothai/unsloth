// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { OpenAIChatChunk } from "../types/api";

export type ContextTruncation = NonNullable<
  OpenAIChatChunk["context_truncated"]
>;

function spreadSum(
  key: "archived_messages" | "recalled_chunks",
  a: number | undefined,
  b: number | undefined,
): Record<string, number> {
  if (a === undefined && b === undefined) return {};
  return { [key]: (a ?? 0) + (b ?? 0) };
}

/** Not `fits`: a fit missing the reply reserve still sends the shortened prompt. */
export function promptWasShortened(
  truncation: ContextTruncation | undefined,
): truncation is ContextTruncation {
  return (truncation?.dropped_messages ?? 0) > 0;
}

export function compactionBoundary(
  truncation: ContextTruncation | undefined,
): number {
  if (!promptWasShortened(truncation)) return 0;
  // Fallback only for turns saved before boundary_messages existed; elsewhere it is a per-refit total.
  return (
    truncation.boundary_messages ??
    (truncation.fits ? (truncation.dropped_messages ?? 0) : 0)
  );
}

export function shouldShowCompactionNotice(
  truncation: ContextTruncation | undefined,
  previousBoundary: number,
): boolean {
  return (
    promptWasShortened(truncation) &&
    (truncation.checkpoint_started === true ||
      compactionBoundary(truncation) > previousBoundary)
  );
}

/**
 * Notice kind: local models say compacted; a cloud connection says summarized (by whom) or dropped.
 */
export type CompactionNoticeKind =
  | "compacted"
  | "summarized"
  | "summarized-by-provider"
  | "dropped"
  | "dropped-after-failed-summary";

export function compactionNoticeKind(
  truncation: ContextTruncation,
): CompactionNoticeKind {
  if (truncation.summarized === true) {
    return truncation.summary_source === "unsloth"
      ? "summarized"
      : "summarized-by-provider";
  }
  if (truncation.summary_failed === true) return "dropped-after-failed-summary";
  if (truncation.summary_failed === false) return "dropped";
  return "compacted";
}

export const COMPACTION_NOTICE_LABEL: Record<CompactionNoticeKind, string> = {
  compacted: "Context compacted",
  summarized: "Earlier messages summarized",
  "summarized-by-provider": "Earlier messages summarized",
  dropped: "Older messages dropped",
  "dropped-after-failed-summary": "Older messages dropped",
};

/** One sentence on what happened; the divider and the toast add what stays available. */
export const COMPACTION_NOTICE_TEXT: Record<CompactionNoticeKind, string> = {
  compacted: "Older messages were dropped from the model's context to make room.",
  summarized:
    "The model wrote a summary of the older messages, and the chat continues from it and the most recent ones.",
  "summarized-by-provider":
    "The provider summarized older messages to make room.",
  dropped:
    "The latest messages left no room for the rest, so the oldest were dropped from the model's context.",
  "dropped-after-failed-summary":
    "A summary of the older messages could not be written, so the oldest were dropped from the model's context instead.",
};

export type CompactionFailureReason = "cut_off" | "timed_out" | "empty" | "error";

export function isCompactionFailureReason(
  value: unknown,
): value is CompactionFailureReason {
  return (
    value === "cut_off" ||
    value === "timed_out" ||
    value === "empty" ||
    value === "error"
  );
}

export const COMPACTION_FAILURE_TEXT: Record<CompactionFailureReason, string> = {
  cut_off: "The model hit its length limit before it finished the summary.",
  timed_out: "The model took too long to start or continue the summary.",
  empty: "The model returned an empty summary.",
  error: "The summary request failed.",
};

/** afterToolCallId is null when the fit ran before the reply began. */
export interface CompactionMarker {
  afterToolCallId: string | null;
  truncation: ContextTruncation;
}

/** A fit that recalled already emitted its `search_conversation`, which belongs after the cut. */
export function compactionAnchorToolCallId(
  toolCalls: ReadonlyArray<{ toolCallId?: unknown; toolName?: unknown }>,
  truncation: ContextTruncation,
): string | null {
  let end = toolCalls.length;
  if (
    (truncation.recalled_chunks ?? 0) > 0 &&
    toolCalls[end - 1]?.toolName === "search_conversation"
  ) {
    end -= 1;
  }
  const id = toolCalls[end - 1]?.toolCallId;
  return typeof id === "string" ? id : null;
}

/** Skips the cut a tool loop replays every round. */
export function appendCompactionMarker(
  markers: CompactionMarker[] | undefined,
  truncation: ContextTruncation,
  afterToolCallId: string | null,
): CompactionMarker[] | undefined {
  if (!promptWasShortened(truncation)) return markers;
  const last = markers?.[markers.length - 1];
  if (
    last &&
    truncation.checkpoint_started !== true &&
    compactionBoundary(truncation) <= compactionBoundary(last.truncation)
  ) {
    return markers;
  }
  return [...(markers ?? []), { afterToolCallId, truncation }];
}

function nonNegativeInt(value: number | undefined): number {
  return Number.isFinite(value) ? Math.max(0, Math.trunc(value as number)) : 0;
}

export function latestTurnOwnTokens(
  truncation: ContextTruncation | null | undefined,
): number {
  // latest_turn_tokens includes the template and tool catalogue; subtract the shared_prompt_tokens floor.
  const latest = nonNegativeInt(truncation?.latest_turn_tokens);
  const shared = Math.min(
    nonNegativeInt(truncation?.shared_prompt_tokens),
    Math.max(0, latest - 1),
  );
  return latest - shared;
}

export function latestTurnIsTheProblem(
  truncation: ContextTruncation | null | undefined,
  budget: number,
): boolean {
  if (!truncation) return false;
  // latest_turn_exact false means a chars/4 estimate, not comparable to tokenizer counts.
  if (!(truncation.latest_turn_exact ?? true)) return false;
  return latestTurnOwnTokens(truncation) > budget;
}

export function historyCannotHelp(
  truncation: ContextTruncation | null | undefined,
): boolean {
  if (!truncation) return false;
  // At or over the window, llama-server refuses whatever is dropped, so a new chat would fail too.
  const irreducible = nonNegativeInt(truncation.irreducible_tokens);
  const window = nonNegativeInt(truncation.context_length);
  return irreducible > 0 && window > 0 && irreducible >= window;
}

export function mergeContextTruncation(
  current: ContextTruncation | undefined,
  incoming: ContextTruncation,
): ContextTruncation {
  if (!current) return incoming;

  const merged = {
    ...current,
    ...incoming,
    dropped_messages: current.dropped_messages + incoming.dropped_messages,
    // Sticky: a later replay fit in the same tool loop must not clear it.
    ...(current.checkpoint_started !== undefined ||
    incoming.checkpoint_started !== undefined
      ? {
          checkpoint_started:
            current.checkpoint_started === true ||
            incoming.checkpoint_started === true,
        }
      : {}),
    prompt_tokens_before:
      current.prompt_tokens_before ?? incoming.prompt_tokens_before,
    prompt_tokens_after:
      incoming.prompt_tokens_after ?? current.prompt_tokens_after,
    // A turn can compact more than once per tool loop, so these accumulate.
    ...spreadSum("archived_messages", current.archived_messages, incoming.archived_messages),
    ...spreadSum("recalled_chunks", current.recalled_chunks, incoming.recalled_chunks),
  };

  // Only a fit that dropped messages says which policy cut them; one that left out thoughts does not.
  if (current.dropped_messages > 0 !== incoming.dropped_messages > 0) {
    const cut = current.dropped_messages > 0 ? current : incoming;
    if (cut.checkpoint === undefined) delete merged.checkpoint;
    else merged.checkpoint = cut.checkpoint;
  }

  // The irreducible diagnosis describes one failed fit, so drop it once a later fit succeeds.
  if (incoming.fits) {
    delete merged.irreducible_tokens;
    delete merged.latest_turn_tokens;
    delete merged.latest_turn_exact;
    delete merged.shared_prompt_tokens;
  }
  return merged;
}
