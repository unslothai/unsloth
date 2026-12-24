// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { resolveToolConfirmation, ToolApprovalGoneError } from "./api/chat-api";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { approvalNeedsCard } from "./voice/approval-brief";

export type ToolDecisionResult =
  | "ok"
  | "retry"
  | "gone"
  | "missing"
  | "needs_card";

// The pending entry clears only once the backend took the decision, so a failed post stays answerable.
export async function decideToolCall(
  toolCallId: string,
  decision: "allow" | "deny",
): Promise<ToolDecisionResult> {
  const store = useChatRuntimeStore.getState();
  if (
    !Object.prototype.hasOwnProperty.call(store.toolConfirmations, toolCallId)
  )
    return "missing";
  const ask = store.toolConfirmations[toolCallId];
  const { sessionId, approvalId } = ask;
  if (decision === "allow" && approvalNeedsCard(toolCallId, ask))
    return "needs_card";
  try {
    if (!(await resolveToolConfirmation(sessionId, approvalId, decision)))
      return "retry";
  } catch (err) {
    return err instanceof ToolApprovalGoneError ? "gone" : "retry";
  }
  useChatRuntimeStore.getState().clearToolConfirmation(toolCallId);
  return "ok";
}
