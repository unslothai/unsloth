// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { useApprovalWaitingStore } from "@/features/chat/utils/approval-waiting";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { cn } from "@/lib/utils";
import { useAui, useAuiState } from "@assistant-ui/react";
import { ArrowDownIcon, EllipsisIcon } from "lucide-react";
import { type FC, useEffect, useLayoutEffect, useState } from "react";
import { type ReadMark, markRead, newReplyCount } from "./new-replies";
import { TooltipIconButton } from "./tooltip-icon-button";
import {
  useIsThreadAtBottom,
  useScrollThreadToBottom,
} from "./use-intent-aware-autoscroll";

// Keeps the dots through the gap between queued replies.
const QUEUE_GAP_MS = 400;
const ICON_SIZE = "size-[calc(var(--ui-icon-size)*1.125)]";

// Hidden with CSS: unmounting would read as a content change to the autoscroll observer.
export const ThreadScrollToBottom: FC = () => {
  const t = useT();
  const aui = useAui();
  const isAtBottom = useIsThreadAtBottom();
  const scrollToBottom = useScrollThreadToBottom();
  const threadId = useAuiState(({ threadListItem }) => threadListItem.id);
  const [mark, setMark] = useState<ReadMark | null>(null);
  useLayoutEffect(() => {
    setMark(
      isAtBottom ? null : markRead(threadId, aui.thread().getState().messages),
    );
  }, [aui, isAtBottom, threadId]);

  const away = !isAtBottom && mark?.threadId === threadId;
  const running = useAuiState(({ thread }) => away && thread.isRunning);
  const [ranJustNow, setRanJustNow] = useState(false);
  useEffect(() => {
    if (running) {
      setRanJustNow(true);
      return;
    }
    const timer = setTimeout(() => setRanJustNow(false), QUEUE_GAP_MS);
    return () => clearTimeout(timer);
  }, [running]);
  const replies = useAuiState(({ thread }) =>
    away && mark ? newReplyCount(mark, thread.messages) : 0,
  );
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const waiting = useApprovalWaitingStore(
    (s) => away && remoteId !== undefined && s.threadIds.has(remoteId),
  );
  const generating = away && !waiting && (running || ranJustNow);

  let label: string | null = null;
  if (replies === 1) label = t("messageActions.newRepliesOne");
  else if (replies > 1)
    label = t("messageActions.newRepliesMany", { count: replies });

  return (
    <TooltipIconButton
      tooltip={t("messageActions.scrollToBottom")}
      variant="outline"
      onClick={() => scrollToBottom("auto")}
      className={cn(
        "aui-thread-scroll-to-bottom pointer-events-auto rounded-full transition-colors p-0 size-[calc(28px*var(--ui-space-scale,1))] bg-background shadow-[0_0_0_0.5px_rgb(0_0_0/0.15)] hover:bg-accent dark:shadow-[0_0_0_0.5px_rgb(255_255_255/0.2)] dark:bg-muted dark:hover:bg-accent",
        label !== null &&
          "w-auto max-w-full gap-[calc(6px*var(--ui-space-scale,1))] px-[calc(11px*var(--ui-space-scale,1))] text-ui-12p5 font-medium",
        isAtBottom && "invisible pointer-events-none",
      )}
    >
      {generating ? (
        <>
          <span className="sr-only">
            {t("shell.navigation.chatGenerating")}
          </span>
          <EllipsisIcon className={cn(ICON_SIZE, "text-primary")} />
        </>
      ) : (
        <ArrowDownIcon strokeWidth={1.75} className={ICON_SIZE} />
      )}
      {label !== null && <span className="min-w-0 truncate">{label}</span>}
    </TooltipIconButton>
  );
};
