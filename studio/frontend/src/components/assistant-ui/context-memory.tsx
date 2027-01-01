// SPDX-License-Identifier: AGPL-3.0-only

import { ContextMemorySection } from "@/components/context-memory-section";
import { Switch } from "@/components/ui/switch";
import { CHAT_PROJECTS_UPDATED_EVENT } from "@/features/chat/api/chat-api";
import { useChatProjectScope } from "@/features/chat/chat-project-scope";
import { useChatMemorySwitch } from "@/features/chat/hooks/use-chat-memory-switch";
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
  onChange,
}: {
  threadId?: string;
  contextLength: number | null;
  connection?: MemoryConnection | null;
  onChange?: () => void;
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
  const projectId = useChatProjectScope();
  const [changes, setChanges] = useState(0);
  const refreshKey = `${running}:${projectsRevision}`;
  const { on, loaded, offHere, projectOff, disabled, toggle } = useChatMemorySwitch(
    { threadId },
    {
      refreshKey,
      onChange: () => {
        setChanges((old) => old + 1);
        onChange?.();
      },
    },
  );
  const unsent = on
    ? "missing_thread"
    : projectOff
      ? "project_disabled"
      : offHere
        ? "thread_disabled"
        : "settings_disabled";
  const providerType = connection?.providerType;
  const providerId = connection?.providerId;
  const model = connection?.model;
  const compactionPercent = connection?.compactionPercent;
  const contextWindow = connection?.contextWindow;
  const load = useCallback(
    async () => {
      if (!threadId)
        return { status: unsent, facts: [], saved_here: [], omitted: 0 } as const;
      return loadChatContextMemory(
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
      );
    },
    [
      threadId,
      unsent,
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
          ...(projectId ? { memoryScope: { projectId } } : {}),
        })
      }
      refreshKey={`${refreshKey}:${changes}`}
      control={
        <Switch
          size="sm"
          className={loaded ? undefined : "invisible"}
          aria-label={t("context.memoryTitle")}
          checked={on}
          disabled={disabled}
          onCheckedChange={toggle}
        />
      }
    />
  );
}
