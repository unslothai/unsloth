// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PlusItemText, PLUS_ITEM_DESCRIPTIONS, plusOffText, usePlusToggle } from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import {
  type LearnedMemory,
  requestLearnedMemory,
} from "@/features/settings/api/learned-memory";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { Brain03Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useState } from "react";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { refreshContextUsage } from "./utils/refresh-context-usage";

// Off turns "Use memory" off account-wide; on turns it on, plus this chat if Settings disabled it.
export function MemoryMenuItem({ threadId }: { threadId?: string | null }) {
  const t = useT();
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const projectId = useChatRuntimeStore((state) => state.activeProjectId);
  const [memory, setMemory] = useState<LearnedMemory | null>(null);
  // A new chat has no thread yet, so name its project to learn the project's memory mode.
  const query = threadId
    ? new URLSearchParams({ thread_id: threadId }).toString()
    : projectId
      ? new URLSearchParams({ project_id: projectId }).toString()
      : "";
  useEffect(() => {
    if (incognito) return;
    let cancelled = false;
    // Submenu mounts this on open, so each open re-reads the switch.
    void requestLearnedMemory(query)
      .then((result) => {
        if (!cancelled) setMemory(result);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [query, incognito]);
  // This switch is account-wide; it cannot turn memory on in a project that has it off.
  const projectOff = memory?.project_mode === "off";
  const on =
    !incognito &&
    !projectOff &&
    Boolean(memory?.enabled && memory.thread_enabled);
  const toggle = usePlusToggle();
  return (
    <DropdownMenuItem
      disabled={incognito || !memory || projectOff}
      className={on ? "text-primary font-medium" : undefined}
      onSelect={() => {
        if (!memory || (on && toggle(on))) return;
        // Unsaved chats read thread_enabled as true, so it is never sent for one.
        const patch = on
          ? { enabled: false }
          : {
              enabled: true,
              ...(memory.thread_enabled ? {} : { thread_enabled: true }),
            };
        void requestLearnedMemory(query, patch)
          .then(() => {
            void refreshContextUsage({ invalidate: true });
          })
          .catch((error: unknown) => {
            toast.error(t("chatExtras.memoryMenu.changeFailed"), {
              description:
                error instanceof Error ? error.message : String(error),
            });
          });
      }}
    >
      <HugeiconsIcon icon={Brain03Icon} strokeWidth={2} />
      <PlusItemText
        label={t("settings.chat.menu.memory")}
        description={
          incognito
            ? "Off in temporary chats"
            : projectOff
              ? "Off for this project"
              : on
              ? plusOffText("Memory")
              : PLUS_ITEM_DESCRIPTIONS.memory
        }
      />
    </DropdownMenuItem>
  );
}
