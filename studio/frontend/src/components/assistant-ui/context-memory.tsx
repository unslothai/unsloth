// SPDX-License-Identifier: AGPL-3.0-only

import { ContextMemorySection } from "@/components/context-memory-section";
import { CHAT_PROJECTS_UPDATED_EVENT } from "@/features/chat/api/chat-api";
import {
  loadChatContextMemory,
  type MemoryConnection,
} from "@/features/settings/api/learned-memory";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import { useAuiState } from "@assistant-ui/react";
import { useCallback, useEffect, useState } from "react";

export function ContextMemory({
  threadId,
  contextLength,
  connection,
}: {
  threadId: string;
  contextLength: number | null;
  connection?: MemoryConnection | null;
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
  return (
    <ContextMemorySection
      title={t("context.memoryTitle")}
      load={load}
      onManage={() =>
        useSettingsDialogStore.getState().openDialog("personalization", {
          scrollTarget: "chat-memory",
        })
      }
      refreshKey={`${running}:${projectsRevision}`}
    />
  );
}
