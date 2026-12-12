// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { type ReactElement, useEffect, useState } from "react";

import { Thread } from "@/components/assistant-ui/thread";
import { Spinner } from "@/components/ui/spinner";
import { TooltipContent, Tooltip } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";

import { ChatRuntimeProvider } from "./runtime-provider";
import {
  type ChatSplit,
  CHAT_SPLIT_DROP_ATTR,
  useChatSplitStore,
} from "./stores/chat-split-store";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { type SplitPaneStatus, useSplitPaneStatus } from "./split-pane-status";
import { trackThreadScroll } from "./thread-scroll-flag";
import { getStoredChatThread } from "./utils/chat-history-storage";

export function SplitPaneStatusChip({
  status,
  className,
}: {
  status: SplitPaneStatus;
  className?: string;
}): ReactElement | null {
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
        className,
      )}
    >
      {status === "generating" ? (
        <Spinner label={label} className="size-3" />
      ) : (
        <span aria-hidden className="size-2 rounded-full bg-amber-600 dark:bg-amber-400" />
      )}
      <span>{label}</span>
    </span>
  );
}

/** The record's title once read, so a rename or an auto-title after the split opened still shows. */
function useSplitTitle(split: ChatSplit): string | null {
  const [title, setTitle] = useState<string | null>(split.title);
  const generating = useChatRuntimeStore((state) =>
    Boolean(state.runningByThreadId[split.threadId]),
  );
  useEffect(() => {
    let cancelled = false;
    void getStoredChatThread(split.threadId).then(
      (record) => {
        if (!cancelled && record?.title) setTitle(record.title);
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
    // Reread when a reply ends: that is when an untitled chat gets its title.
  }, [split.threadId, generating]);
  return title;
}

export function SplitChatPane({
  split,
  focused,
}: {
  split: ChatSplit;
  focused: boolean;
}): ReactElement {
  const t = useT();
  const title = useSplitTitle(split);
  const status = useSplitPaneStatus(split.threadId);
  const close = useChatSplitStore((state) => state.close);
  // Unmounting the runtime cancels its reply, so the pane stays open until the reply ends.
  const closeBlocked = status !== "idle";
  const closeLabel = closeBlocked
    ? t("shell.splitView.closeWhileGenerating")
    : t("shell.splitView.close");
  return (
    <section
      data-split-chat-pane=""
      data-focused={focused ? "true" : undefined}
      aria-label={title ?? t("shell.splitView.paneLabel")}
      className="flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden border-l border-border/70"
    >
      <div className="flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-center gap-2 pl-4 pr-2">
        <span
          aria-hidden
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
                if (!closeBlocked) close();
              }}
              className={cn(
                "flex size-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-[10px] text-nav-fg transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                closeBlocked
                  ? "cursor-not-allowed opacity-50"
                  : "cursor-pointer hover:bg-nav-surface-hover hover:text-black dark:hover:text-white",
              )}
            >
              <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-icon" />
            </button>
          </TooltipPrimitive.Trigger>
          <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
            {closeLabel}
          </TooltipContent>
        </Tooltip>
      </div>
      <div
        ref={trackThreadScroll}
        data-thread-scroll-host=""
        className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden"
      >
        <ChatRuntimeProvider
          modelType="base"
          projectId={split.projectId}
          initialThreadId={split.threadId}
          syncActiveThreadId={false}
          listThreads={false}
          splitPane={true}
        >
          <Thread hideWelcome={true} />
        </ChatRuntimeProvider>
      </div>
    </section>
  );
}

/** Covers the right half of the chat while a saved chat is dragged from the sidebar. */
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
