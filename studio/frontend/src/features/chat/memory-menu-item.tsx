// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import {
  type LearnedMemory,
  requestLearnedMemory,
} from "@/features/settings/api/learned-memory";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { Brain03Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useState } from "react";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { refreshContextUsage } from "./utils/refresh-context-usage";

/** Ticked when memory reaches this chat. Off turns "Use memory" off everywhere; on turns it back on,
 *  and on for this chat if Settings turned it off here. `threadId` is omitted where no single chat
 *  applies (compare). Temporary chats never use memory, so it is disabled there. */
export function MemoryMenuItem({ threadId }: { threadId?: string | null }) {
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const [memory, setMemory] = useState<LearnedMemory | null>(null);
  const query = threadId
    ? new URLSearchParams({ thread_id: threadId }).toString()
    : "";
  useEffect(() => {
    if (incognito) return;
    let cancelled = false;
    // The submenu mounts this on open, so each open reads the current switch.
    void requestLearnedMemory(query)
      .then((result) => {
        if (!cancelled) setMemory(result);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [query, incognito]);
  const on = !incognito && Boolean(memory?.enabled && memory.thread_enabled);
  return (
    <DropdownMenuItem
      disabled={incognito || !memory}
      className={on ? "text-primary font-medium" : undefined}
      onSelect={() => {
        if (!memory) return;
        // A chat not saved yet reads thread_enabled as true, so this never asks to set it on one.
        const patch = on
          ? { enabled: false }
          : {
              enabled: true,
              ...(memory.thread_enabled ? {} : { thread_enabled: true }),
            };
        void requestLearnedMemory(query, patch)
          .then(() => {
            void refreshContextUsage({ invalidate: true });
            toast(on ? "Memory off" : "Memory on", {
              description: on
                ? "Chats won't use or save memories. Your saved memories are kept."
                : "Chats use your saved memories and can remember new things.",
            });
          })
          .catch((error: unknown) => {
            toast.error("Couldn't change memory", {
              description:
                error instanceof Error ? error.message : String(error),
            });
          });
      }}
    >
      <HugeiconsIcon icon={Brain03Icon} strokeWidth={2} />
      Memory
      {on ? (
        <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="ml-auto" />
      ) : null}
    </DropdownMenuItem>
  );
}
