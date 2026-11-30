// SPDX-License-Identifier: AGPL-3.0-only

import { getChatThread } from "@/features/chat/api/chat-api";
import { ContextMemorySection } from "@/components/context-memory-section";
import { refreshContextUsage, useChatRuntimeStore } from "@/features/chat";
import {
  loadChatContextMemory,
  requestLearnedMemory,
} from "@/features/settings/api/learned-memory";
import { useAuiState } from "@assistant-ui/react";
import { useCallback } from "react";

export function ContextMemory({
  threadId,
  contextLength,
  onChange,
}: {
  threadId: string;
  contextLength: number;
  onChange: () => void;
}) {
  const running = useAuiState(({ thread }) => thread.isRunning);
  const load = useCallback(
    async () =>
      loadChatContextMemory(
        threadId,
        contextLength,
        (await getChatThread(threadId))?.projectId,
      ),
    [threadId, contextLength],
  );
  async function setEnabled(enabled: boolean) {
    await requestLearnedMemory(
      new URLSearchParams({ thread_id: threadId }).toString(),
      { thread_enabled: enabled },
    );
    if (useChatRuntimeStore.getState().activeThreadId === threadId) {
      void refreshContextUsage({ invalidate: true });
    }
    onChange();
  }
  return (
    <ContextMemorySection
      title="Memory in this chat"
      load={load}
      onEnabledChange={setEnabled}
      disabled={running}
      refreshKey={running}
    />
  );
}
