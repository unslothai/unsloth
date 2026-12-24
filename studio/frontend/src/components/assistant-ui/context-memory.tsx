// SPDX-License-Identifier: AGPL-3.0-only

import { ContextMemorySection } from "@/components/context-memory-section";
import { refreshContextUsage, useChatRuntimeStore } from "@/features/chat";
import { CHAT_PROJECTS_UPDATED_EVENT } from "@/features/chat/api/chat-api";
import {
  loadChatContextMemory,
  type MemoryConnection,
  requestLearnedMemory,
} from "@/features/settings/api/learned-memory";
import { useT } from "@/i18n";
import { useAuiState } from "@assistant-ui/react";
import { useCallback, useEffect, useState } from "react";

export function ContextMemory({
  threadId,
  contextLength,
  connection,
  onChange,
}: {
  threadId: string;
  contextLength: number | null;
  connection?: MemoryConnection | null;
  onChange: () => void;
}) {
  const t = useT();
  const running = useAuiState(({ thread }) => thread.isRunning);
  // A project's memory mode decides what this chat gets.
  const [projectsRevision, setProjectsRevision] = useState(0);
  useEffect(() => {
    const bump = () => setProjectsRevision((old) => old + 1);
    window.addEventListener(CHAT_PROJECTS_UPDATED_EVENT, bump);
    return () => window.removeEventListener(CHAT_PROJECTS_UPDATED_EVENT, bump);
  }, []);
  const providerType = connection?.providerType;
  const providerId = connection?.providerId;
  const model = connection?.model;
  const compactionPercent = connection?.compactionPercent;
  const contextWindow = connection?.contextWindow;
  const load = useCallback(
    () =>
      loadChatContextMemory(
        threadId,
        contextLength,
        t("context.memoryLoadFailed"),
        {
          providerType,
          providerId,
          model,
          compactionPercent,
          contextWindow,
        },
      ),
    [
      threadId,
      contextLength,
      providerType,
      providerId,
      model,
      compactionPercent,
      contextWindow,
      t,
    ],
  );
  async function setEnabled(enabled: boolean) {
    await requestLearnedMemory(
      new URLSearchParams({ thread_id: threadId }).toString(),
      { thread_enabled: enabled },
      t("context.memorySaveFailed"),
    );
    if (useChatRuntimeStore.getState().activeThreadId === threadId) {
      void refreshContextUsage({ invalidate: true });
    }
    onChange();
  }
  return (
    <ContextMemorySection
      title={t("context.memoryTitle")}
      load={load}
      onEnabledChange={setEnabled}
      disabled={running}
      refreshKey={`${running}:${projectsRevision}`}
    />
  );
}
