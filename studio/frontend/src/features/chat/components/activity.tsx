// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import { Spinner } from "@/components/ui/spinner";
import { useBrowserStore } from "@/features/browser";
import { SurfaceHeader } from "@/features/browser/surface-tab";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  Activity01Icon,
  Alert02Icon,
  CheckmarkCircle02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { create } from "zustand";
import { useChatActive } from "../runtime-provider";
import {
  type ActivityState,
  type ToolActivity,
  arrangeActivity,
  chatToolActivity,
  toolLabel,
} from "../lib/activity";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  terminalResearchStatuses,
  useResearchRunStore,
} from "../stores/research-run-store";
import { useSideChatRunning } from "./side-chat";
import { PlanSection, useTaskList } from "./task-list";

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

/** The tool running now, as Activity names it, for the header Summary; null when none is. */
export function useRunningToolLabel(): string | null {
  return useToolActivityStore(
    (state) => {
      const item = state.items.find((entry) => entry.state === "running");
      return item ? toolLabel(item.tool) : null;
    },
  );
}

export function useHasToolActivity(): boolean {
  return useToolActivityStore((state) => state.items.length > 0);
}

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

const ROW_HOVER =
  "hover:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)]";

function Row({ item, failedLabel }: { item: Item; failedLabel: string }) {
  return (
    <li
      className={cn(
        "group/row relative flex items-center gap-1 rounded-md pr-1",
        ROW_HOVER,
      )}
    >
      <button
        type="button"
        onClick={item.open}
        className="flex min-w-0 flex-1 cursor-pointer items-center gap-3 rounded-md px-3 py-2 text-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <StateIcon state={item.state} />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-ui-13p5 text-foreground">
            {item.label}
          </span>
          {item.detail ? (
            <span
              dir="auto"
              className="block truncate text-ui-12 text-muted-foreground"
            >
              {item.detail}
            </span>
          ) : null}
        </span>
        {item.state === "failed" ? (
          <span className="shrink-0 rounded-full bg-destructive/10 px-2 py-0.5 text-ui-10p5 font-medium text-destructive">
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
      label: toolLabel(tool.tool),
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

const GROUP_LABEL = "px-3 text-ui-12 font-medium text-muted-foreground";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-1">
      <h3 className={GROUP_LABEL}>{title}</h3>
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
  // The model's checklist leads: what it means to do, then what it ran.
  const plan = useTaskList();
  if (!plan && running.length === 0 && finished.length === 0) {
    return (
      <div className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {t("browser.surfaces.activityEmpty")}
      </div>
    );
  }
  return (
    <div className="flex size-full min-h-0 flex-col bg-background">
      <SurfaceHeader
        icon={Activity01Icon}
        title={t("browser.surfaces.activity")}
        subtitle={t("browser.surfaces.activityDescription")}
      />
      <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-2 py-3">
        {plan ? <PlanSection items={plan} /> : null}
        {running.length > 0 ? (
          <Section title={t("browser.surfaces.activityRunning")}>
            <ul className="flex flex-col">
              {running.map((item) => (
                <Row key={item.id} item={item} failedLabel={failedLabel} />
              ))}
            </ul>
          </Section>
        ) : null}
        {finished.length > 0 ? (
          <section className="flex flex-col gap-1">
            <div className="flex items-center gap-1 pe-1">
              <button
                type="button"
                aria-expanded={showFinished}
                onClick={() => setShowFinished(!showFinished)}
                className={cn(
                  GROUP_LABEL,
                  "flex min-w-0 flex-1 cursor-pointer items-center gap-1.5 rounded-md py-1 text-start transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                )}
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
              <button
                type="button"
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
                className={cn(
                  "shrink-0 cursor-pointer rounded-full px-2.5 py-1 text-ui-12 text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  ROW_HOVER,
                )}
              >
                {t("browser.surfaces.activityClear")}
              </button>
            </div>
            {showFinished ? (
              <ul className="flex flex-col">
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
