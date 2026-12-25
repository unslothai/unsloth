// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PlusItemText, PLUS_ITEM_DESCRIPTIONS, usePlusToggle } from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import type { LearnedMemory } from "@/features/settings/api/learned-memory";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { Brain03Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useState } from "react";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import {
  loadChatMemory,
  turnMemoryOffForChat,
  turnMemoryOn,
} from "./utils/chat-memory-switch";

// Off is for this chat; Settings turns memory off everywhere. On also turns it on everywhere if it was off.
export function MemoryMenuItem({
  threadId,
  pairId,
  temporary,
}: {
  /** Unset until the chat is created; an unsent chat carries its choice into the first send. */
  threadId?: string;
  pairId?: string;
  temporary?: boolean;
}) {
  const t = useT();
  const incognito = useChatRuntimeStore((state) => state.incognito) || temporary;
  const projectId = useChatRuntimeStore((state) => state.activeProjectId);
  const [memory, setMemory] = useState<LearnedMemory | null>(null);
  useEffect(() => {
    if (incognito) return;
    let cancelled = false;
    // Submenu mounts this on open, so each open re-reads the switch.
    void loadChatMemory({ threadId, pairId }, projectId)
      .then((result) => {
        if (!cancelled) setMemory(result);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [threadId, pairId, projectId, incognito]);
  // A project that has memory off wins over both switches.
  const projectOff = memory?.project_mode === "off";
  const on =
    !incognito &&
    !projectOff &&
    Boolean(memory?.enabled && memory.thread_enabled);
  const offHere = Boolean(memory?.enabled && !memory.thread_enabled);
  const toggle = usePlusToggle();
  const failed = (error: unknown) => {
    toast.error(t("chatExtras.memoryMenu.changeFailed"), {
      description: error instanceof Error ? error.message : String(error),
    });
  };
  return (
    <DropdownMenuItem
      disabled={incognito || !memory || projectOff}
      className={on ? "text-primary font-medium" : undefined}
      onSelect={() => {
        if (!memory || (on && toggle(on))) return;
        const chat = { threadId, pairId };
        if (on) {
          void turnMemoryOffForChat(chat).catch(failed);
          return;
        }
        void turnMemoryOn(chat, memory)
          .then((undo) => {
            if (!undo) return;
            toast.success(t("chatExtras.memoryMenu.onEverywhere"), {
              action: {
                label: t("chatExtras.git.undo"),
                onClick: () => void undo().catch(failed),
              },
            });
          })
          .catch(failed);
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
                ? t("chatExtras.memoryMenu.turnOffHere")
                : offHere
                  ? t("chatExtras.memoryMenu.offHere")
                  : PLUS_ITEM_DESCRIPTIONS.memory
        }
      />
    </DropdownMenuItem>
  );
}
