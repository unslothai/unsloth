// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DEEP_RESEARCH_STARTED_MARKER = "Deep Research has started";

export const DEEP_RESEARCH_QUESTION_MAX_CHARS = 2000;

export type DeepResearchToolEvent = {
  type?: unknown;
  tool_call_id?: unknown;
  arguments?: unknown;
  result?: unknown;
  awaiting_confirmation?: unknown;
};

export type DeepResearchHandoff = {
  /** "": research the user's message; null: no handoff. */
  question: string | null;
  pendingCallId: string;
  pendingQuestion: string;
  hiddenCallIds: Set<string>;
};

export function newDeepResearchHandoff(): DeepResearchHandoff {
  return {
    question: null,
    pendingCallId: "",
    pendingQuestion: "",
    hiddenCallIds: new Set(),
  };
}

export function readDeepResearchToolEvent(
  handoff: DeepResearchHandoff,
  event: DeepResearchToolEvent,
): boolean {
  const callId =
    typeof event.tool_call_id === "string" ? event.tool_call_id : "";
  if (event.type === "tool_start") {
    const args = event.arguments;
    const question =
      args && typeof args === "object"
        ? String((args as { question?: unknown }).question ?? "").trim()
        : "";
    if (handoff.question === null && question) {
      handoff.pendingCallId = callId;
      handoff.pendingQuestion = Array.from(question)
        .slice(0, DEEP_RESEARCH_QUESTION_MAX_CHARS)
        .join("");
    }
    // Hiding Allow/Deny hangs the loop.
    if (event.awaiting_confirmation === true) {
      return false;
    }
    handoff.hiddenCallIds.add(callId);
    return true;
  }
  if (event.type !== "tool_end") {
    return false;
  }
  const result = typeof event.result === "string" ? event.result : "";
  if (
    result.startsWith(DEEP_RESEARCH_STARTED_MARKER) &&
    handoff.question === null
  ) {
    handoff.question =
      callId === handoff.pendingCallId ? handoff.pendingQuestion : "";
  }
  return handoff.hiddenCallIds.has(callId);
}
