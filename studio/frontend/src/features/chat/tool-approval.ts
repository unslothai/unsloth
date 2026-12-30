// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { getAuthSessionEpoch } from "@/features/auth";
import { COMPUTER_USE_TOOL } from "@/features/computer-use/summary";
import { resolveToolConfirmation, ToolApprovalGoneError } from "./api/chat-api";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { hasChatFullAccess } from "./utils/chat-full-access";

export async function applyRememberedToolApproval(toolCallId: string): Promise<void> {
  const runtime = useChatRuntimeStore.getState();
  const confirmation = runtime.toolConfirmations[toolCallId];
  if (!confirmation) return;
  const { approvalId, sessionId, autoAllowKey, threadId, toolName, runId, mcpConnection } = confirmation;
  if (
    !approvalId || !threadId || !toolName || toolName === COMPUTER_USE_TOOL ||
    confirmation.imageDisclosure || confirmation.quoted || confirmation.paidPicture || confirmation.toolRule || confirmation.rememberedApproval ||
    autoAllowKey !== `${sessionId || "_default"}:${threadId}` ||
    runtime.alwaysAllowToolsBySession.get(autoAllowKey)?.get(toolName) !== (mcpConnection ?? "") ||
    hasChatFullAccess(runtime.chatFullAccessGrants, threadId, runId)
  ) return;

  const epoch = getAuthSessionEpoch();
  const update = (status: "pending" | "retry" | "gone") => {
    useChatRuntimeStore.setState((state) => ({
      toolConfirmations: {
        ...state.toolConfirmations,
        [toolCallId]: { ...state.toolConfirmations[toolCallId], rememberedApproval: status },
      },
    }));
  };
  update("pending");
  let resolved = false;
  let failure: "retry" | "gone" = "retry";
  try {
    resolved = await resolveToolConfirmation(sessionId, approvalId, "allow");
  } catch (err) {
    if (err instanceof ToolApprovalGoneError) failure = "gone";
  }
  const current = useChatRuntimeStore.getState();
  const pending = current.toolConfirmations[toolCallId];
  if (
    getAuthSessionEpoch() !== epoch || pending?.approvalId !== approvalId ||
    pending.sessionId !== sessionId || pending.rememberedApproval !== "pending"
  ) return;
  if (resolved) current.clearToolConfirmation(toolCallId);
  else update(failure);
}

export function useToolAwaitingApproval(toolCallId?: string): boolean {
  return useChatRuntimeStore(
    (s) =>
      !!toolCallId &&
      Object.prototype.hasOwnProperty.call(s.toolConfirmations, toolCallId),
  );
}
