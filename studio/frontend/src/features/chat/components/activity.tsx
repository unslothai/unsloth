// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import { Spinner } from "@/components/ui/spinner";
import { useBrowserStore } from "@/features/browser";
import { SurfaceHeader } from "@/features/browser/surface-tab";
import { type TranslationKey, useLocale, useT } from "@/i18n";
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
import {
  type ReactNode,
  useCallback,
  useEffect,
  useMemo,
  useState,
} from "react";
import { create } from "zustand";
import {
  type ActivityState,
  type ActivityTranslate,
  type ToolActivity,
  arrangeActivity,
  chatToolActivity,
  describeActivity,
  describeGroup,
  groupActivity,
} from "../lib/activity";
import type { TaskItem } from "../lib/task-list";
import { useChatActive } from "../runtime-provider";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  terminalResearchStatuses,
  useResearchRunStore,
} from "../stores/research-run-store";
import { useSideChatRunning } from "./side-chat";
import { PlanSection, useTaskList } from "./task-list";

/** One call as the view shows it: plain data, so any agent can feed Activity. */
export type ActivityEntry = Pick<
  ToolActivity,
  "id" | "kind" | "subject" | "action" | "files" | "delta" | "state"
> & {
  /** Overrides the sentence built from kind and subject. */
  text?: string;
  open: () => void;
};
type Item = ActivityEntry;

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

function useActivityTranslate(): ActivityTranslate {
  const t = useT();
  return useCallback(
    (key, values) => t(`chatExtras.activity.${key}` as TranslationKey, values),
    [t],
  );
}

/** What is running now, as one sentence, for the header Summary; null when nothing is. */
export function useRunningActivityLine(): string | null {
  const tr = useActivityTranslate();
  const item = useToolActivityStore((state) =>
    state.items.find((entry) => entry.state === "running"),
  );
  return item ? describeActivity(item, tr) : null;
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
  if (state === "running") return <Spinner className="size-4 shrink-0" />;
  return (
    <HugeiconsIcon
      icon={state === "failed" ? Alert02Icon : CheckmarkCircle02Icon}
      strokeWidth={1.5}
      className={cn(
        "size-4 shrink-0",
        state === "failed" ? "text-destructive" : "text-muted-foreground",
      )}
    />
  );
}

// The chat's Files list rows, so the panel's lists read alike.
const ROW =
  "group/row relative flex items-center rounded-md transition-colors hover:bg-accent";
const ROW_BUTTON =
  "flex min-h-menu-row min-w-0 flex-1 cursor-pointer items-center gap-2.5 rounded-md px-3 py-2 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none";

function Row({ item, tr }: { item: Item; tr: ActivityTranslate }) {
  return (
    <li className={ROW}>
      <button type="button" onClick={item.open} className={ROW_BUTTON}>
        <StateIcon state={item.state} />
        <span
          dir="auto"
          className={cn(
            "min-w-0 flex-1 truncate text-sm",
            item.state === "failed" ? "text-destructive" : "text-foreground",
          )}
        >
          {item.text ?? describeActivity(item, tr)}
        </span>
      </button>
    </li>
  );
}

/** A run of same-kind calls as one line; opening it lists each call. */
function GroupRow({
  items,
  tr,
  locale,
}: {
  items: Item[];
  tr: ActivityTranslate;
  locale: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <li className="flex flex-col">
      <div className={ROW}>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className={ROW_BUTTON}
        >
          <StateIcon state="done" />
          <span
            dir="auto"
            className="min-w-0 flex-1 truncate text-sm text-foreground"
          >
            {describeGroup(items, tr, locale)}
          </span>
          <HugeiconsIcon
            icon={open ? ChevronDownStandardIcon : ChevronRightStandardIcon}
            strokeWidth={2}
            className="size-3.5 shrink-0 text-muted-foreground rtl:-scale-x-100"
          />
        </button>
      </div>
      {open ? (
        <ul className="flex flex-col ps-[calc(26px*var(--ui-space-scale,1))]">
          {items.map((item) => (
            <Row key={item.id} item={item} tr={tr} />
          ))}
        </ul>
      ) : null}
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
      ...tool,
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
        kind: "research",
        subject: runTitle ?? t("browser.surfaces.research"),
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
        kind: "tool",
        subject: "",
        text: t("chatExtras.activity.side"),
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

/** The chat runtime's calls and steps, fed to Activity. */
export function ActivityPanel() {
  const chat = useBrowserStore((state) => state.chat);
  return (
    <ActivityView
      calls={useActivityItems(chat)}
      plan={useTaskList()}
      clearKey={chat}
    />
  );
}

/** Activity from plain data: the to-do steps, then the calls, newest first. `clearKey` scopes Clear finished. */
export function ActivityView({
  calls: items,
  plan,
  clearKey: chat,
}: {
  calls: readonly ActivityEntry[];
  plan: readonly TaskItem[] | null;
  clearKey: string;
}) {
  const t = useT();
  const cleared = useClearedStore((state) => state.cleared[chat]) ?? NONE;
  const [showFinished, setShowFinished] = useState(false);
  const { running, finished } = arrangeActivity(items, cleared);
  const tr = useActivityTranslate();
  const locale = useLocale();
  // The model's checklist leads: what it means to do, then what it ran.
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
                <Row key={item.id} item={item} tr={tr} />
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
                className="shrink-0 cursor-pointer rounded-full px-2.5 py-1 text-ui-12 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {t("browser.surfaces.activityClear")}
              </button>
            </div>
            {showFinished ? (
              <ul className="flex flex-col">
                {groupActivity(finished).map((group) =>
                  group.items.length > 1 ? (
                    <GroupRow
                      key={group.id}
                      items={group.items}
                      tr={tr}
                      locale={locale}
                    />
                  ) : (
                    <Row key={group.id} item={group.items[0] as Item} tr={tr} />
                  ),
                )}
              </ul>
            ) : null}
          </section>
        ) : null}
      </div>
    </div>
  );
}
