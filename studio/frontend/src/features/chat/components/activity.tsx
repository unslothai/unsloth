// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useBrowserStore } from "@/features/browser";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import { Alert02Icon, CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { create } from "zustand";
import { useChatActive } from "../runtime-provider";
import {
  type ActivityState,
  type ToolActivity,
  arrangeActivity,
  chatToolActivity,
} from "../lib/activity";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  terminalResearchStatuses,
  useResearchRunStore,
} from "../stores/research-run-store";
import { useSideChatRunning } from "./side-chat";

type Item = {
  id: string;
  state: ActivityState;
  label: string;
  detail: string;
  open: () => void;
};

const useToolActivityStore = create<{ items: ToolActivity[] }>(() => ({
  items: [],
}));
// Cleared finished items by chat key (browser store `chat`); a view filter, never a deletion.
const useClearedStore = create<{
  cleared: Record<string, ReadonlySet<string>>;
}>(() => ({ cleared: {} }));
const NONE: ReadonlySet<string> = new Set();

export function useToolsRunning(): boolean {
  return useToolActivityStore((state) =>
    state.items.some((item) => item.state === "running"),
  );
}

export function useHasToolActivity(): boolean {
  return useToolActivityStore((state) => state.items.length > 0);
}

/** Publishes the chat's tool calls for the side panel's Activity tab. */
export function ActivityBridge() {
  // A string, so streamed text that adds no call does not re-render.
  const serialized = useAuiState(({ thread }) => {
    const live = thread.isRunning ? thread.messages.at(-1) : undefined;
    return JSON.stringify(chatToolActivity(thread.messages, live));
  });
  // Compare keeps this runtime mounted behind it; its hidden chat's calls must not show there.
  const shown = useChatActive();
  useEffect(() => {
    useToolActivityStore.setState({
      items: shown ? (JSON.parse(serialized) as ToolActivity[]) : [],
    });
  }, [serialized, shown]);
  useEffect(() => () => useToolActivityStore.setState({ items: [] }), []);
  return null;
}

function StateIcon({ state }: { state: ActivityState }) {
  if (state === "running") return <Spinner className="size-3.5 shrink-0" />;
  return (
    <HugeiconsIcon
      icon={state === "failed" ? Alert02Icon : CheckmarkCircle02Icon}
      strokeWidth={1.75}
      className={cn(
        "size-3.5 shrink-0",
        state === "failed" ? "text-destructive" : "text-muted-foreground",
      )}
    />
  );
}

function Row({ item, failedLabel }: { item: Item; failedLabel: string }) {
  return (
    <li>
      <button
        type="button"
        onClick={item.open}
        className="flex w-full min-w-0 items-center gap-2.5 rounded-md px-2 py-1.5 text-start transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        <StateIcon state={item.state} />
        <span className="shrink-0 font-mono text-xs text-foreground">
          {item.label}
        </span>
        <span
          dir="auto"
          className="min-w-0 flex-1 truncate text-xs text-muted-foreground"
        >
          {item.detail}
        </span>
        {item.state === "failed" ? (
          <span className="shrink-0 text-xs text-destructive">
            {failedLabel}
          </span>
        ) : null}
      </button>
    </li>
  );
}

function useActivityItems(chat: string): Item[] {
  const t = useT();
  const tools = useToolActivityStore((state) => state.items);
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const runId = useResearchRunStore((state) =>
    threadId ? state.latestRunByThreadId[threadId] : undefined,
  );
  const runStatus = useResearchRunStore((state) =>
    runId ? state.sessions[runId]?.run.status : undefined,
  );
  const runTitle = useResearchRunStore((state) =>
    runId ? state.sessions[runId]?.run.plan?.title : undefined,
  );
  const sideRunning = useSideChatRunning(chat);
  return useMemo(() => {
    const items: Item[] = tools.map((tool) => ({
      id: tool.id,
      state: tool.state,
      label: tool.tool,
      detail: tool.detail,
      open: () => requestJumpToMessage(tool.messageId),
    }));
    if (runId && runStatus) {
      items.push({
        id: `research:${runId}`,
        state:
          runStatus === "failed"
            ? "failed"
            : terminalResearchStatuses.has(runStatus)
              ? "done"
              : "running",
        label: t("browser.surfaces.research"),
        detail: runTitle ?? "",
        open: () =>
          useBrowserStore
            .getState()
            .openSurface({ surface: "research", runId }),
      });
    }
    if (sideRunning) {
      items.push({
        id: "side",
        state: "running",
        label: t("browser.surfaces.side"),
        detail: "",
        open: () => useBrowserStore.getState().openSurface({ surface: "side" }),
      });
    }
    return items;
  }, [tools, runId, runStatus, runTitle, sideRunning, t]);
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-1">
      <h3 className="px-2 text-xs font-medium text-muted-foreground">
        {title}
      </h3>
      {children}
    </section>
  );
}

export function ActivityPanel() {
  const t = useT();
  const chat = useBrowserStore((state) => state.chat);
  const items = useActivityItems(chat);
  const cleared = useClearedStore((state) => state.cleared[chat]) ?? NONE;
  const [showFinished, setShowFinished] = useState(false);
  const { running, finished } = arrangeActivity(items, cleared);
  const failedLabel = t("browser.surfaces.activityFailed");
  if (running.length === 0 && finished.length === 0) {
    return (
      <div className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {t("browser.surfaces.activityEmpty")}
      </div>
    );
  }
  return (
    <div className="size-full overflow-y-auto">
      <div className="flex flex-col gap-4 p-4">
        <h2 className="px-2 text-ui-15 font-medium text-foreground">
          {t("browser.surfaces.activity")}
        </h2>
        {running.length > 0 ? (
          <Section title={t("browser.surfaces.activityRunning")}>
            <ul>
              {running.map((item) => (
                <Row key={item.id} item={item} failedLabel={failedLabel} />
              ))}
            </ul>
          </Section>
        ) : null}
        {finished.length > 0 ? (
          <section className="flex flex-col gap-1">
            <div className="flex items-center gap-1">
              <button
                type="button"
                aria-expanded={showFinished}
                onClick={() => setShowFinished(!showFinished)}
                className="flex min-w-0 flex-1 items-center gap-1 rounded-md px-2 py-1 text-start text-xs font-medium text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                <HugeiconsIcon
                  icon={
                    showFinished
                      ? ChevronDownStandardIcon
                      : ChevronRightStandardIcon
                  }
                  strokeWidth={2}
                  className="size-3.5 shrink-0 rtl:-scale-x-100"
                />
                {t("browser.surfaces.activityFinished", {
                  count: finished.length,
                })}
              </button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="h-6 px-2 text-xs text-muted-foreground"
                onClick={() =>
                  useClearedStore.setState((state) => ({
                    cleared: {
                      ...state.cleared,
                      [chat]: new Set([
                        ...cleared,
                        ...finished.map((item) => item.id),
                      ]),
                    },
                  }))
                }
              >
                {t("browser.surfaces.activityClear")}
              </Button>
            </div>
            {showFinished ? (
              <ul>
                {finished.map((item) => (
                  <Row key={item.id} item={item} failedLabel={failedLabel} />
                ))}
              </ul>
            ) : null}
          </section>
        ) : null}
      </div>
    </div>
  );
}
