// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function maxTokensIsTheLimit({
  cap,
  contextLength,
  promptTokens,
}: {
  cap: number | null;
  contextLength: number | null;
  promptTokens: number | null;
}): boolean {
  const window = contextLength ?? Number.POSITIVE_INFINITY;
  if (cap === null || cap >= window) {
    return false;
  }
  if (promptTokens === null) {
    return true;
  }
  return promptTokens + cap < window;
}

export type LengthStopCause =
  | "max_tokens"
  | "context_length"
  | "context_window"
  | "unknown";

export function lengthStopCause({
  cap,
  contextLength,
  promptTokens,
  completionTokens,
}: {
  cap: number | null;
  contextLength: number | null;
  promptTokens: number | null;
  completionTokens: number | null;
}): LengthStopCause {
  if (contextLength === null && cap !== null) {
    if (completionTokens === null) {
      return "unknown";
    }
    return completionTokens < cap ? "context_window" : "max_tokens";
  }
  return maxTokensIsTheLimit({ cap, contextLength, promptTokens })
    ? "max_tokens"
    : "context_length";
}

export function lengthIncompleteReason(
  cause: LengthStopCause,
): "context_window" | "length" {
  return cause === "context_window" ? "context_window" : "length";
}

export function studioAnswerTokens(
  timings: { predicted_n?: unknown; source?: unknown } | null | undefined,
  replyTokens: number | undefined,
): number | null {
  if (timings?.source !== "studio" || replyTokens === undefined) return null;
  const count = timings.predicted_n;
  return typeof count === "number" && Number.isFinite(count) && count < replyTokens
    ? count
    : null;
}

/** Usage counts may omit reasoning, so they cannot prove exhaustion. */
export function windowEvidenceCount(
  timings: { predicted_n?: unknown; source?: unknown } | null | undefined,
): number | null {
  if (timings?.source === "studio") return null;
  const count = timings?.predicted_n;
  return typeof count === "number" && Number.isFinite(count) ? count : null;
}
