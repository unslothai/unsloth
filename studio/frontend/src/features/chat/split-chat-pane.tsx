// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { CharacterStage } from "@/features/characters";
import { NativeAttachmentTargetContext } from "@/features/native-intents/attachment-target";
import { useAuiState } from "@assistant-ui/react";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { type ReactElement, useCallback, useEffect, useLayoutEffect, useState } from "react";

import { Thread } from "@/components/assistant-ui/thread";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";

import { subscribeChatHistoryUpdated } from "./api/chat-api";
import { ChatRuntimeProvider, SplitLoadErrorContext } from "./runtime-provider";
import { isAsleep } from "./utils/chat-sleep";
import type { SplitPaneStatus } from "./split-pane-status";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import {
  CHAT_SPLIT_DROP_ATTR,
  type ChatSplit,
  changeSplit,
  useChatSplitStore,
} from "./stores/chat-split-store";
import { trackThreadScroll } from "./thread-scroll-flag";
import { getStoredChatThreadReadResult } from "./utils/chat-history-storage";
import { isChatThreadDeleted, onChatThreadsDeleted } from "./utils/chat-thread-tombstones";

function SplitPaneStatusChip({
  status,
}: { status: SplitPaneStatus }): ReactElement | null {
  const t = useT();
  if (status === "idle") return null;
  const label =
    status === "approval"
      ? t("shell.navigation.chatAwaitingApproval")
      : t("shell.navigation.chatGenerating");
  return (
    <span
      data-testid="split-pane-status"
      data-status={status}
      className={cn(
        "flex h-6 shrink-0 items-center gap-1.5 rounded-full px-2 text-ui-12 font-medium",
        status === "approval"
          ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
          : "bg-muted text-muted-foreground",
      )}
    >
      {status === "generating" ? (
        <Spinner label={label} className="size-3" />
      ) : (
        <span
          aria-hidden={true}
          className="size-2 rounded-full bg-amber-600 dark:bg-amber-400"
        />
      )}
      <span>{label}</span>
    </span>
  );
}

type PaneProps = {
  split: ChatSplit;
  attachmentTargetKey: string;
  focused: boolean;
  status: SplitPaneStatus;
  children: ReactElement;
  onCompactionCountChange: (threadId: string, count: number) => void;
};

export function SplitChatPane(props: PaneProps): ReactElement {
  const [attempt, setAttempt] = useState(0);
  return <SplitAttempt key={attempt} {...props} retry={() => setAttempt(attempt + 1)} />;
}

function SplitAttempt({ retry, ...props }: PaneProps & { retry: () => void }): ReactElement {
  const { split } = props;
  const [failed, setFailed] = useState(false);
  const fail = useCallback(() => setFailed(true), []);
  return (
    <SplitLoadErrorContext.Provider value={fail}>
      <ChatRuntimeProvider
        modelType="base"
        projectId={split.projectId}
        initialThreadId={split.threadId}
        syncActiveThreadId={false}
        listThreads={false}
        splitPane={true}
        onCompactionCountChange={props.onCompactionCountChange}
      >
        {props.children}
        <SplitContent {...props} retry={failed ? retry : undefined} />
      </ChatRuntimeProvider>
    </SplitLoadErrorContext.Provider>
  );
}

function SplitContent({ split, attachmentTargetKey, focused, status, retry }: PaneProps & { retry?: () => void }): ReactElement {
  const ready = useAuiState(({ threadListItem, thread }) =>
    threadListItem.remoteId === split.threadId && !thread.isLoading,
  );
  const running = useAuiState(({ thread }) => thread.isRunning);
  useLayoutEffect(() => {
    if (!running) return;
    useChatSplitStore.setState({ runtimeRunning: true });
    return () => useChatSplitStore.setState({ runtimeRunning: false });
  }, [running]);
  const t = useT();
  const { title, threadId } = split;
  const [pendingClose, setPendingClose] = useState(false);
  useEffect(() => {
    if (pendingClose && status === "idle") changeSplit(useChatRuntimeStore.getState(), null);
  }, [pendingClose, status]);
  useEffect(() => {
    const close = () => {
      const state = useChatSplitStore.getState();
      if (state.split?.threadId !== threadId) return;
      state.cancelParked?.();
      setPendingClose(!changeSplit(useChatRuntimeStore.getState(), null));
    };
    let revision = 0;
    const stop = subscribeChatHistoryUpdated(async ({ thread, coalesce, savedMessageThreadId }) => {
      if (thread ? thread.id !== threadId : coalesce || savedMessageThreadId) return;
      const current = ++revision;
      if (!thread) {
        const result = await getStoredChatThreadReadResult(threadId, { bounded: true }).catch(() => null);
        if (!result || result.unread || revision !== current) return;
        thread = result.thread;
        if (!thread && isChatThreadDeleted(threadId)) return;
      }
      if (!thread || thread.archived || isAsleep(thread, Date.now())) {
        close();
        return;
      }
      setPendingClose(false);
      if (
        thread.title !== title ||
        (thread.projectId ?? null) !== split.projectId
      ) {
        useChatSplitStore.setState({
          split: {
            threadId,
            title: thread.title,
            projectId: thread.projectId ?? null,
          },
        });
      }
    });
    const unwatch = onChatThreadsDeleted((ids) => {
      if (ids.includes(threadId)) close();
    });
    return () => {
      revision++;
      stop();
      unwatch();
    };
  }, [threadId, title, split.projectId]);
  const closeBlocked = status !== "idle";
  const closeLabel = closeBlocked
    ? t("shell.splitView.closeWhileGenerating")
    : t("shell.splitView.close");
  return (
    <section
      data-split-chat-pane=""
      tabIndex={-1}
      data-focused={focused ? "true" : undefined}
      aria-label={title ?? t("shell.splitView.paneLabel")}
      className="flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden border-l border-border/70"
    >
      <div className="flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-center gap-2 pl-4 pr-2">
        <span
          aria-hidden={true}
          className={cn(
            "size-1.5 shrink-0 rounded-full transition-colors",
            focused ? "bg-primary" : "bg-transparent",
          )}
        />
        <span
          data-testid="split-pane-title"
          className="min-w-0 flex-1 truncate text-ui-13p5 font-medium text-foreground"
        >
          {title ?? t("shell.splitView.paneLabel")}
        </span>
        <SplitPaneStatusChip status={status} />
        <Tooltip>
          <TooltipPrimitive.Trigger asChild={true}>
            {/* aria-disabled, not disabled: the tooltip still has to explain why. */}
            <button
              type="button"
              data-testid="split-pane-close"
              aria-label={closeLabel}
              aria-disabled={closeBlocked || undefined}
              onClick={() => {
                if (!closeBlocked)
                  changeSplit(useChatRuntimeStore.getState(), null);
              }}
              className={cn(
                "flex size-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-[10px] text-nav-fg transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                closeBlocked
                  ? "cursor-not-allowed opacity-50"
                  : "cursor-pointer hover:bg-nav-surface-hover hover:text-black dark:hover:text-white",
              )}
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={1.75}
                className="size-icon"
              />
            </button>
          </TooltipPrimitive.Trigger>
          <TooltipContent
            side="bottom"
            sideOffset={6}
            className="tooltip-compact"
          >
            {closeLabel}
          </TooltipContent>
        </Tooltip>
      </div>
      <div
        ref={trackThreadScroll}
        data-thread-scroll-host=""
        className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden [--studio-chat-header-height:0px] [--studio-content-top-inset:0px]"
      >
        {retry ? (
          <div role="alert" className="m-auto flex flex-col items-center gap-3 text-sm">
            {t("chatComposer.toast.loadChatFailed")}
            <Button variant="outline" size="sm" onClick={retry}>{t("messageActions.retry")}</Button>
          </div>
        ) : !ready ? (
          <Spinner className="m-auto" label={t("common.loading")} />
        ) : (
          <NativeAttachmentTargetContext.Provider value={{ key: attachmentTargetKey, threadId }}>
            <CharacterStage threadId={threadId} splitPane={true}>
              <Thread hideWelcome={true} targetThreadId={split.threadId} />
            </CharacterStage>
          </NativeAttachmentTargetContext.Provider>
        )}
      </div>
    </section>
  );
}

export function SplitDropZone(): ReactElement | null {
  const t = useT();
  const dragging = useChatSplitStore((state) => state.dragging);
  if (!dragging) return null;
  return (
    <div
      {...{ [CHAT_SPLIT_DROP_ATTR]: "" }}
      data-testid="split-drop-zone"
      className="pointer-events-none absolute bottom-2 right-2 top-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px))] z-40 flex w-[min(50%,32rem)] items-center justify-center rounded-2xl border-2 border-dashed border-primary/60 bg-primary/10 text-ui-13p5 font-medium text-foreground"
    >
      {t("shell.splitView.dropHere")}
    </div>
  );
}
