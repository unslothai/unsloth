// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { useResearchRunStore } from "@/features/chat/stores/research-run-store";
import { useApprovalWaitingStore } from "@/features/chat/utils/approval-waiting";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { cn } from "@/lib/utils";
import { useAui, useAuiState } from "@assistant-ui/react";
import { ArrowDownIcon, EllipsisIcon } from "lucide-react";
import {
  type FC,
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import {
  type ReadMark,
  answerStarts,
  markRead,
  newReplies,
} from "./new-replies";
import { subscribeMountedRows } from "./progressive-messages";
import { TooltipIconButton } from "./tooltip-icon-button";
import {
  useIsThreadAtBottom,
  useScrollThreadToBottom,
} from "./use-intent-aware-autoscroll";

// Keeps the dots through the gap between queued replies.
const QUEUE_GAP_MS = 400;
// Rides out collapsing thinking, and a cut reply that restarts empty.
const SETTLE_MS = 200;
const ICON_SIZE = "size-[calc(var(--ui-icon-size)*1.125)]";

/** New replies still below the button. */
function useRepliesBelow(
  buttonRef: RefObject<HTMLButtonElement | null>,
  mark: ReadMark | null,
  setMark: (mark: ReadMark) => void,
  replies: number,
  running: boolean,
): number {
  const aui = useAui();
  const [below, setBelow] = useState(0);
  useEffect(() => {
    const button = buttonRef.current;
    const viewport = button?.closest(".aui-thread-viewport");
    if (!button || !viewport || !mark) {
      setBelow(0);
      return;
    }
    const messages = aui.thread().getState().messages;
    const marks = new Map<Element, ReadMark>();
    const covered =
      viewport.getBoundingClientRect().bottom -
      button.getBoundingClientRect().top;
    const observer = new IntersectionObserver(
      (entries) => {
        let seen: ReadMark | undefined;
        for (const entry of entries) {
          const next = marks.get(entry.target);
          if (
            entry.isIntersecting &&
            next &&
            next.lastIndex > (seen?.lastIndex ?? -1)
          ) {
            seen = next;
          }
        }
        if (seen) setMark(seen);
      },
      { root: viewport, rootMargin: `0px 0px -${Math.ceil(covered)}px 0px` },
    );
    const watch = () => {
      for (const index of newReplies(mark, messages)) {
        const message = messages[index];
        const row = viewport.querySelector(
          `[data-message-id="${CSS.escape(message.id)}"]`,
        );
        const start = answerStarts(message).at(-1);
        const answer =
          row?.querySelector(`[data-chat-text-part="${start}"]`) ??
          (running ? null : row);
        if (!answer || marks.has(answer)) continue;
        const read = messages.slice(0, index + 1);
        marks.set(answer, markRead(mark.threadId, read, mark.at));
        observer.observe(answer);
      }
    };
    watch();
    // A long chat unmounts rows far from view and mounts new nodes on the way back.
    const unsubscribe = subscribeMountedRows(watch);
    const timer = setTimeout(() => setBelow(replies), SETTLE_MS);
    return () => {
      clearTimeout(timer);
      unsubscribe();
      observer.disconnect();
    };
  }, [aui, buttonRef, mark, setMark, replies, running]);
  return below;
}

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
    away && mark ? newReplies(mark, thread.messages).length : 0,
  );
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const asking = useApprovalWaitingStore(
    (s) => away && remoteId !== undefined && s.threadIds.has(remoteId),
  );
  // After a reload Deep Research goes on without a thread run.
  const research = useResearchRunStore((s) =>
    away && remoteId !== undefined
      ? s.sessions[s.latestRunByThreadId[remoteId]]?.run.status
      : undefined,
  );
  const waiting =
    asking || research === "awaiting_approval" || research === "paused";
  const generating =
    away &&
    !waiting &&
    (running ||
      ranJustNow ||
      research === "planning" ||
      research === "queued" ||
      research === "running");

  const buttonRef = useRef<HTMLButtonElement>(null);
  const below = useRepliesBelow(buttonRef, mark, setMark, replies, running);
  const unseen = away ? below : 0;

  let label: string | null = null;
  if (unseen === 1) label = t("messageActions.newRepliesOne");
  else if (unseen > 1)
    label = t("messageActions.newRepliesMany", { count: unseen });

  return (
    <TooltipIconButton
      ref={buttonRef}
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
