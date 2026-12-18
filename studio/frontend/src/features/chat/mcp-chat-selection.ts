// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "sonner";
import { getChatProject } from "./api/chat-api";
import { mcpServerScope, resolveProjectId } from "./api/chat-adapter";
import { listMcpServers } from "./api/mcp-servers-api";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";

export function listChatMcpServers(
  threadId: string | null,
  projectId: string | null,
  waitForPendingMutations = true,
  minimumMutationEpoch = 0,
) {
  return Promise.all([
    listMcpServers({ waitForPendingMutations, minimumMutationEpoch }),
    resolveProjectId(threadId ?? undefined, undefined, {
      composerProjectId: projectId, rethrowReadFailure: true,
    }).then((id) => id ? getChatProject(id) : null),
  ]);
}

export async function setMcpEnabledForChat(enabled: boolean): Promise<boolean> {
  const state = useChatRuntimeStore.getState();
  if (!enabled || state.mcpChatServerIds?.length !== 0) {
    state.setMcpEnabledForChat(enabled);
    return true;
  }
  // The last unchecked app left an explicit empty scope. Both the palette and
  // the composer must restore only apps available to this chat.
  try {
    const threadId = state.activeThreadId;
    const [rows, project] = await listChatMcpServers(threadId, state.activeProjectId);
    const current = useChatRuntimeStore.getState();
    if (current.mcpChatEpoch !== state.mcpChatEpoch ||
        current.activeProjectId !== state.activeProjectId ||
        current.mcpChatServerIds !== state.mcpChatServerIds) return false;
    // Project allowlists may exceed the request limit. Filter first, then let
    // selectMcpServers bound only the enabled apps that survived both restrictions.
    const projectIds = project?.mcpServerIds;
    const assistantIds = mcpServerScope(current.activeThreadId).mcp_server_ids;
    const allowed = rows.filter((s) =>
      s.is_enabled && (!projectIds || projectIds.includes(s.id)) &&
      (!assistantIds || assistantIds.includes(s.id)),
    );
    if (!allowed.length) {
      toast.info("No apps are available in this chat.");
      return false;
    }
    current.selectMcpServers(allowed.map((s) => s.id));
    return true;
  } catch {
    toast.error("Could not load apps for this chat.");
    return false;
  }
}
