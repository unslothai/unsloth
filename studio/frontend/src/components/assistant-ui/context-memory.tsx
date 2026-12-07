// SPDX-License-Identifier: AGPL-3.0-only

import { ContextMemorySection } from "@/components/context-memory-section";
import { refreshContextUsage, useChatRuntimeStore } from "@/features/chat";
import {
  loadChatContextMemory,
  requestLearnedMemory,
} from "@/features/settings/api/learned-memory";
import { useT } from "@/i18n";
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
  const t = useT();
  const running = useAuiState(({ thread }) => thread.isRunning);
  const load = useCallback(
    () =>
      loadChatContextMemory(
        threadId,
        contextLength,
        t("context.memoryLoadFailed"),
      ),
    [threadId, contextLength, t],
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
      refreshKey={running}
    />
  );
}
