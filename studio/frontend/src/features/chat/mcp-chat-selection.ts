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
  // An empty scope means the last app was unchecked: restore only apps this chat can use.
  try {
    const threadId = state.activeThreadId;
    const [rows, project] = await listChatMcpServers(threadId, state.activeProjectId);
    const current = useChatRuntimeStore.getState();
    if (current.mcpChatEpoch !== state.mcpChatEpoch ||
        current.activeProjectId !== state.activeProjectId ||
        current.mcpChatServerIds !== state.mcpChatServerIds) return false;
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

export async function addMcpServersToChat(ids: string[], chatEpoch: number | null): Promise<void> {
  const state = useChatRuntimeStore.getState();
  if (!ids.length || state.mcpChatEpoch !== chatEpoch) return;
  if (state.mcpEnabledForChat && !state.mcpChatServerIds) return;
  // One the chat already uses needs no adding, and may be unchecked while the project loads.
  const wanted = state.mcpEnabledForChat ? ids.filter((id) => !state.mcpChatServerIds?.includes(id)) : ids;
  if (!wanted.length) return;
  let projectIds: string[] | null | undefined;
  let enabled: string[];
  try {
    const projectId = await resolveProjectId(state.activeThreadId ?? undefined, undefined, {
      composerProjectId: state.activeProjectId, rethrowReadFailure: true,
    });
    projectIds = projectId ? (await getChatProject(projectId))?.mcpServerIds : null;
    // Read last: the server may be switched off again while the project loads.
    enabled = (await listMcpServers()).filter((server) => server.is_enabled).map((server) => server.id);
  } catch {
    toast.error("Could not load apps for this chat.");
    return;
  }
  const current = useChatRuntimeStore.getState();
  if (current.mcpChatEpoch !== chatEpoch || current.activeProjectId !== state.activeProjectId) return;
  const assistantIds = mcpServerScope(current.activeThreadId).mcp_server_ids;
  for (const id of wanted) {
    if (!enabled.includes(id) || (projectIds && !projectIds.includes(id)) || (assistantIds && !assistantIds.includes(id))) continue;
    if (!current.includeMcpServer(id)) return;
  }
}
