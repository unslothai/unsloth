// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sandboxSessionIdFor } from "@/components/assistant-ui/sandbox-files";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useEffect, useState } from "react";
import { type FoundEdit, editsByFile, foundEdits } from "../lib/chat-edits";
import { stableList } from "../lib/stable-list";
import { useChatActive } from "../runtime-provider";
import { useEditsStore } from "../stores/chat-edits-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { CHAT_FILE_ICON_BUTTON } from "./chat-file-icon";
import { useFilesProjectId } from "./chat-files-menu";

export function EditsBridge() {
  const projectId = useFilesProjectId();
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);
  const session =
    sandboxSessionIdFor(remoteId ?? activeThreadId ?? undefined, projectId) ??
    "";
  const [stable] = useState(() => stableList<FoundEdit>());
  const found = useAuiState(({ thread }) => {
    const live = thread.isRunning ? thread.messages.at(-1) : undefined;
    return stable(session ? foundEdits(thread.messages, live) : []);
  });
  const shown = useChatActive();
  useEffect(() => {
    useEditsStore.setState({
      files: shown ? editsByFile(found, session) : [],
      session,
    });
  }, [found, session, shown]);
  useEffect(() => () => useEditsStore.setState({ files: [] }), []);
  return null;
}

export function Counts({
  added,
  removed,
  className,
}: { added: number; removed: number; className?: string }) {
  if (!added && !removed) return null;
  return (
    <span className={cn("shrink-0 text-xs tabular-nums", className)}>
      {added ? (
        <span className="text-emerald-700 dark:text-emerald-400">+{added}</span>
      ) : null}
      {added && removed ? " " : null}
      {removed ? (
        <span className="text-red-700 dark:text-red-400">−{removed}</span>
      ) : null}
    </span>
  );
}

export function RowAction({
  icon,
  label,
  pressed,
  onClick,
}: {
  icon: IconSvgElement;
  label: string;
  pressed?: boolean;
  onClick: () => void;
}) {
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          aria-pressed={pressed}
          onClick={onClick}
          className={CHAT_FILE_ICON_BUTTON}
        >
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
        </button>
      </TooltipPrimitive.Trigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}
