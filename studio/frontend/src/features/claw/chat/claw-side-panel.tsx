// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  BellIcon,
  Clock01Icon,
  Settings01Icon,
  TrashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type CSSProperties, type ReactElement, type ReactNode, Suspense, isValidElement, lazy, useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { SegmentedPill } from "@/components/segmented-control";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import { Spinner } from "@/components/ui/spinner";
import { CLAW_PANEL_WIDTH_MIN, clampClawPanelWidth, useClawPanelWidth } from "@/hooks/use-claw-panel-width";
import { formatTokenCount, formatTokenCountFull, useChatPreferencesStore } from "@/features/chat";
import { type TranslationKey, useT } from "@/i18n";
import { MessageCircleIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { deleteClawConversation, getClawJobs, listClawConversations, saveClawSummaryOpen } from "../api";
import { jobTitle } from "../jobs/job-name";
import { outcomeLabel, useJobSchedule, useWhen, verdictDot } from "../jobs/run-labels";
import { keepPanelOpen, onClawEffect, useClawStore } from "../store";
import type { ClawConversation, ClawJob, ClawJobs, ClawRun } from "../types";
import { ApprovalItem } from "./claw-approval-item";
import { type ConversationGroup, conversationGroup } from "./conversation-groups";
import { conversationStamp, conversationTitle, conversationWhen } from "./conversation-labels";
import { clawRunState, modelLabel } from "./claw-state";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { ClawAvatarEditor, ClawAvatarImage, ClawNameField } from "./claw-avatar";
import { FilterLinesIcon, SummaryIcon } from "./summary-icon";
import { TopicIcon } from "./topic-icon";
import { uncoverPanel, useSummaryCovered } from "./panel-room";
import { useClawView } from "./use-claw-view";

const ClawJobsPane = lazy(() =>
  import("../jobs/claw-jobs-pane").then((module) => ({ default: module.ClawJobsPane })),
);
const ClawMemoryPane = lazy(() =>
  import("../memory/claw-memory-pane").then((module) => ({ default: module.ClawMemoryPane })),
);
const ClawSettingsPane = lazy(() =>
  import("../settings/claw-settings-pane").then((module) => ({ default: module.ClawSettingsPane })),
);


type PanelTab = "activity" | "chats" | "jobs" | "memory" | "settings";

const DOT: Record<string, string> = {
  running: "bg-primary",
  starting: "bg-amber-500 animate-pulse",
  stopped: "bg-muted-foreground/60",
  error: "bg-destructive",
};
const LIST = "flex flex-col gap-0.5 px-2.5 pb-6";

/** Kept with the agent, so it holds in every browser and on any port; this browser's copy avoids a flash. */
export function setClawPanelOpen(open: boolean): void {
  const changed = useClawStore.getState().panelOpen !== open;
  useClawStore.setState({ panelOpen: open, panelChosen: true });
  if (changed) void saveClawSummaryOpen(open).catch(() => undefined);
  keepPanelOpen(open);
}

export function ClawAvatar({ size, badge = true }: { size: "sm" | "lg"; badge?: boolean }): ReactElement {
  const status = useClawStore((state) => state.status);
  const { busy } = useClawLifecycle();
  const state = clawRunState(status, busy);
  const waiting = (status?.approvals ?? []).filter((approval) => approval.outcome === null).length;
  return (
    <span className={cn("relative block shrink-0", size === "sm" ? "size-12" : "size-16")}>
      <ClawAvatarImage />
      {size === "lg" ? null : (
      <span
          className={cn(
            "absolute rounded-full ring-2 ring-background",
            size === "sm" ? "right-0 bottom-0.5 size-2.5" : "right-0.5 bottom-1 size-3",
            DOT[state],
          )}
          data-claw-state={state}
        />
      )}
      {badge && waiting > 0 ? (
        <span className="absolute -top-0.5 -right-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-amber-500 px-1 text-[10px] font-semibold leading-none text-white tabular-nums ring-2 ring-background">
          {waiting}
        </span>
      ) : null}
    </span>
  );
}

function askForPanel(): void {
  uncoverPanel();
  setClawPanelOpen(true);
}

export function useOpenPanel(): (tab: PanelTab) => void {
  const { setPane } = useClawView();
  return useCallback(
    (tab: PanelTab) => {
      askForPanel();
      if (tab === "activity" || tab === "chats") {
        useClawStore.setState({ panelTab: tab });
        setPane("chat");
      } else {
        setPane(tab);
      }
    },
    [setPane],
  );
}

type VisibleTab = "activity" | "chats" | "jobs" | "customize";

const VISIBLE_TABS: readonly VisibleTab[] = ["activity", "chats", "jobs", "customize"];
const TAB_ICONS: Record<VisibleTab, typeof BellIcon> = {
  activity: BellIcon,
  chats: MessageCircleIcon,
  jobs: Clock01Icon,
  customize: Settings01Icon,
};

// Sized over the header row's own control height, which made the hover an oval.
const panelIconButton = (className?: string) =>
  cn(HEADER_ICON_BUTTON, "size-[calc(34px*var(--ui-space-scale,1))]! rounded-full", className);
// Not on the whole panel: its Summary button must stay exactly where the chat header shows it.
const SLIDE_IN = "animate-in fade-in slide-in-from-right-8 duration-200";
const PANEL_ICON = "size-[calc(var(--icon-size)*1.15)]";

type FilterKind = "progress" | "attention" | "completed";
type Filter = { kind: FilterKind | null; hideScheduled: boolean };
type ChatRange = "week" | "month";
type ChatFilter = { range: ChatRange | null; hideUntitled: boolean };

function FilterMenu({ active, id, children }: { active: boolean; id: string; children: ReactNode }): ReactElement {
  const t = useT();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          className={panelIconButton("relative aria-expanded:bg-nav-surface-hover")}
          aria-label={t("claw.panel.filterBy")}
          title={t("claw.panel.filterBy")}
          data-claw-filter={id}
        >
          <HugeiconsIcon icon={FilterLinesIcon} strokeWidth={1.75} className={PANEL_ICON} />
          {active ? <span className="absolute top-0.5 right-0.5 size-2 rounded-full bg-primary ring-2 ring-background" /> : null}
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="pill-menu menu-soft-surface w-56 border-0 ring-0">
        <DropdownMenuLabel className="text-ui-12 font-normal text-muted-foreground">{t("claw.panel.filterBy")}</DropdownMenuLabel>
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function ConversationFilter({ value, onChange }: { value: ChatFilter; onChange: (next: ChatFilter) => void }): ReactElement {
  const t = useT();
  const ranges: [ChatRange, TranslationKey][] = [
    ["week", "browser.pages.lastWeek"],
    ["month", "browser.pages.lastMonth"],
  ];
  return (
    <FilterMenu id="chats" active={value.range !== null || value.hideUntitled}>
      {ranges.map(([range, label]) => (
        <DropdownMenuCheckboxItem
          key={range}
          checked={value.range === range}
          onCheckedChange={(checked) => onChange({ ...value, range: checked ? range : null })}
        >
          {t(label)}
        </DropdownMenuCheckboxItem>
      ))}
      <DropdownMenuSeparator />
      <DropdownMenuCheckboxItem
        checked={value.hideUntitled}
        onCheckedChange={(checked) => onChange({ ...value, hideUntitled: checked === true })}
      >
        {t("claw.panel.hideUntitled")}
      </DropdownMenuCheckboxItem>
    </FilterMenu>
  );
}

function ActivityFilter({ value, onChange }: { value: Filter; onChange: (next: Filter) => void }): ReactElement {
  const t = useT();
  const active = value.kind !== null || value.hideScheduled;
  const kinds: [FilterKind, TranslationKey][] = [
    ["progress", "claw.panel.inProgress"],
    ["attention", "claw.panel.attention"],
    ["completed", "claw.panel.completed"],
  ];
  return (
    <FilterMenu id="activity" active={active}>
      {kinds.map(([kind, label]) => (
        <DropdownMenuCheckboxItem
          key={kind}
          checked={value.kind === kind}
          onCheckedChange={(checked) => onChange({ ...value, kind: checked ? kind : null })}
        >
          {t(label)}
        </DropdownMenuCheckboxItem>
      ))}
      <DropdownMenuSeparator />
      <DropdownMenuCheckboxItem
        checked={value.hideScheduled}
        onCheckedChange={(checked) => onChange({ ...value, hideScheduled: checked === true })}
      >
        {t("claw.panel.hideScheduled")}
      </DropdownMenuCheckboxItem>
    </FilterMenu>
  );
}

export function useTogglePanel(): { shown: boolean; toggle: () => void } {
  const panelOpen = useClawStore((state) => state.panelOpen);
  const { pane, setPane } = useClawView();
  const covered = useSummaryCovered();
  const shown = !covered && (panelOpen || pane !== "chat");
  const toggle = useCallback(() => {
    if (shown) {
      setClawPanelOpen(false);
      if (pane !== "chat") setPane("chat");
    } else {
      askForPanel();
    }
  }, [shown, pane, setPane]);
  return { shown, toggle };
}

export function SummaryToggle(): ReactElement {
  const t = useT();
  const { shown, toggle } = useTogglePanel();
  return (
    <button
      type="button"
      className={panelIconButton()}
      onClick={toggle}
      aria-label={t("claw.panel.summary")}
      aria-pressed={shown}
      title={t("claw.panel.summary")}
      data-claw-panel-toggle=""
    >
      <HugeiconsIcon icon={SummaryIcon} strokeWidth={1.75} className="size-icon" />
    </button>
  );
}

export function ClawSidePanel(): ReactElement {
  const t = useT();
  const showMeter = useChatPreferencesStore((state) => state.showContextWindowUsage);
  const { pane } = useClawView();
  const localTab = useClawStore((state) => state.panelTab);
  const waiting = useClawStore(
    (state) => (state.status?.approvals ?? []).filter((approval) => approval.outcome === null).length,
  );
  const openPanel = useOpenPanel();
  const tab: PanelTab = pane === "chat" ? localTab : pane;
  const visible: VisibleTab = tab === "memory" || tab === "settings" ? "customize" : tab;
  const labels: Record<VisibleTab, string> = {
    activity: t("claw.panel.activity"),
    chats: t("characters.profile.chats"),
    jobs: t("claw.tabs.jobs"),
    customize: t("claw.tabs.settings"),
  };
  const [filter, setFilter] = useState<Filter>({ kind: null, hideScheduled: false });
  const [chatFilter, setChatFilter] = useState<ChatFilter>({ range: null, hideUntitled: false });
  const asideRef = useRef<HTMLElement>(null);
  const { toggle } = useTogglePanel();
  const { width, max, scale, stored, setWidth, resetWidth } = useClawPanelWidth();
  return (
    <aside
      ref={asideRef}
      style={{ "--claw-panel-width": `${width * scale}px` } as CSSProperties}
      className="relative z-[45] flex h-full min-h-0 w-(--claw-panel-width) shrink-0 flex-col border-l border-border/60 bg-background max-md:absolute max-md:inset-0 max-md:z-50 max-md:w-full max-md:border-l-0"
      data-claw-panel={tab}
    >
      <PanelResizeHandle
        edge="left"
        open
        width={width}
        stored={stored}
        min={CLAW_PANEL_WIDTH_MIN}
        max={max}
        scale={scale}
        clamp={clampClawPanelWidth}
        setWidth={setWidth}
        resetWidth={resetWidth}
        onToggle={toggle}
        target={() => asideRef.current}
        cssVar="--claw-panel-width"
        rootVar="--claw-panel-live-width"
        rootVarTargets={() => Array.from(document.querySelectorAll<HTMLElement>("[data-claw-header]"))}
        measure={() => (asideRef.current?.getBoundingClientRect().width ?? 0) / scale}
        label={t("claw.panel.resize")}
        toggleLabel={t("claw.panel.show")}
        collapseHint={t("shell.resize.collapse")}
        expandHint={t("shell.resize.expand")}
        dragHint={t("shell.resize.drag")}
        dataSlot="claw-panel-resize-handle"
        className="max-md:hidden"
      />
      <div className="flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start justify-between pt-[var(--studio-chat-header-padding-top,11px)] pr-[calc(var(--thread-scrollbar-gutter,10px)+0.5rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))] pl-[calc(0.75rem*var(--ui-space-scale,1))] [&>*]:flex [&>*]:h-[var(--studio-chat-control-height,34px)] [&>*]:items-center">
        {tab === "activity" ? (
          <ActivityFilter value={filter} onChange={setFilter} />
        ) : tab === "chats" ? (
          <ConversationFilter value={chatFilter} onChange={setChatFilter} />
        ) : (
          <span />
        )}
        <SummaryToggle />
      </div>
      <div className={cn("shrink-0", SLIDE_IN)}>
        <ClawIdentity showMeter={showMeter} />
        <Tabs
          value={visible}
          onValueChange={(value) => openPanel(value === "customize" ? "settings" : (value as Exclude<VisibleTab, "customize">))}
          className="mx-5 mt-3 mb-4 flex shrink-0 items-center"
        >
          <TabsList
            unstyled={true}
            aria-label={t("claw.tabs.label")}
            className="hub-tab-toggle relative flex h-9 w-full rounded-full p-1"
          >
            {VISIBLE_TABS.map((value, index) => (
              <TabsTrigger
                key={value}
                value={value}
                indicator={<SegmentedPill group="claw-panel-tabs" />}
                className="h-full min-w-0 cursor-pointer border-0 p-0 [&>span:last-child]:size-full"
                data-claw-tab={value}
              >
                <Tooltip>
                  <TooltipTrigger asChild={true}>
                    <span className="flex size-full items-center justify-center">
                      {index > 0 ? (
                        <span
                          aria-hidden={true}
                          className={cn(
                            "absolute inset-y-1.5 start-0 w-px bg-border transition-opacity",
                            (value === visible || VISIBLE_TABS[index - 1] === visible) && "opacity-0",
                          )}
                        />
                      ) : null}
                      <span className="relative flex">
                        <HugeiconsIcon
                          icon={TAB_ICONS[value]}
                          strokeWidth={1.75}
                          className="size-icon"
                        />
                        {value === "activity" && waiting > 0 ? (
                          <span className="absolute -top-1.5 -right-2 flex h-3.5 min-w-3.5 items-center justify-center rounded-full bg-amber-500 px-0.5 text-[9px] font-semibold leading-none text-white tabular-nums">
                            {waiting}
                          </span>
                        ) : null}
                      </span>
                      <span className="sr-only">{labels[value]}</span>
                    </span>
                  </TooltipTrigger>
                  <TooltipContent side="top">{labels[value]}</TooltipContent>
                </Tooltip>
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
      </div>
      <div className={cn("relative flex min-h-0 flex-1 flex-col overflow-y-auto", SLIDE_IN)} data-claw-panel-scroll="">
        <div aria-hidden={true} className="pointer-events-none sticky top-0 z-10 -mb-1 h-3 shrink-0 bg-gradient-to-b from-background to-transparent" />
        {tab === "activity" ? (
          <ActivityList filter={filter} />
        ) : tab === "chats" ? (
          <ConversationList filter={chatFilter} />
        ) : (
          <Suspense fallback={<Spinner className="mx-auto my-10 size-4" />}>
            <div
              className="flex flex-1 flex-col pt-3 [&_[data-claw-pane]]:px-5"
            >
              {tab === "jobs" ? (
                <ClawJobsPane />
              ) : tab === "memory" ? (
                <ClawMemoryPane />
              ) : (
                <ClawSettingsPane />
              )}
            </div>
          </Suspense>
        )}
      </div>
    </aside>
  );
}

function ClawIdentity({ showMeter }: { showMeter: boolean }): ReactElement {
  const t = useT();
  const [editingName, setEditingName] = useState(false);
  const status = useClawStore((state) => state.status);
  const connection = useClawStore((state) => state.connection);
  const { busy } = useClawLifecycle();
  const { openSettings } = useClawView();
  const state = clawRunState(status, busy);
  const name = status?.name || t("claw.defaultName");
  const model = status?.model;
  const facts: ReactNode[] = [
    <span key="state" className={cn("inline-flex items-center gap-1.5", state === "error" && "text-destructive")} title={state === "error" ? (status?.last_error ?? undefined) : undefined}>
      <span className={cn("size-1.5 rounded-full", DOT[state])} />
      {status?.controller === "cli" && state === "running" ? t("claw.state.cli") : t(`claw.state.${state}` as TranslationKey)}
    </span>,
  ];
  if (connection === "lost") facts.push(<span key="conn" className="text-amber-700 dark:text-amber-400">{t("claw.status.reconnecting")}</span>);
  if (status) {
    if (status.access === "full") {
      facts.push(
        <button
          key="access"
          type="button"
          onClick={() => openSettings("approvals")}
          data-claw-status-link="approvals"
          className="cursor-pointer text-destructive hover:underline"
        >
          {t("claw.status.fullAccess")}
        </button>,
      );
    }
    const telegram = status.channels.telegram;
    if (status.running && telegram.token_set && telegram.paired) {
      const bad = telegram.enabled && !telegram.connected;
      facts.push(
        <button
          key="tg"
          type="button"
          onClick={() => openSettings("telegram")}
          data-claw-status-link="telegram"
          className={cn("cursor-pointer hover:text-foreground", bad && "text-destructive")}
        >
          {!telegram.enabled
            ? t("claw.status.telegramOff")
            : bad
              ? t("claw.status.telegramError")
              : t("claw.status.telegramConnected")}
        </button>,
      );
    }
    const tokens = status.context_tokens;
    const window = status.model.context;
    if (showMeter && tokens && window) {
      facts.push(
        <span
          key="context"
          className={cn("tabular-nums", tokens > window * 0.85 && "text-amber-600 dark:text-amber-400")}
          title={t("claw.status.contextTitle", {
            tokens: formatTokenCountFull(tokens),
            window: formatTokenCountFull(window),
          })}
          data-claw-context=""
        >
          {formatTokenCount(tokens)} / {formatTokenCount(window)}
        </span>,
      );
    }
  }
  return (
    <div className="flex flex-col items-center px-5 text-center" data-claw-status-strip="">
      <span className="group/avatar relative">
        <ClawAvatar size="lg" badge={false} />
        <ClawAvatarEditor name={name} />
      </span>
      {editingName ? (
        <ClawNameField name={name} onDone={() => setEditingName(false)} />
      ) : (
        <button
          type="button"
          onClick={() => setEditingName(true)}
          className="mt-2 cursor-text rounded-full px-2 font-heading text-ui-20 font-semibold tracking-[-0.02em] transition-colors hover:bg-nav-surface-hover"
          title={t("claw.avatar.editName")}
        >
          {name}
        </button>
      )}
      <div className="mt-0.5 flex flex-wrap items-center justify-center gap-x-2 text-ui-11 text-muted-foreground">
        {facts.map((fact, index) => (
          <span key={isValidElement(fact) ? fact.key : null} className="flex items-center gap-2">
            {index > 0 ? <span aria-hidden={true}>·</span> : null}
            {fact}
          </span>
        ))}
      </div>
      {status?.running && model?.state === "loading" ? (
        <span className="mt-1 text-ui-12 text-muted-foreground">
          {t("claw.status.modelLoading", { model: modelLabel(model.name ?? model.id) || t("claw.status.modelUnknown") })}
        </span>
      ) : null}
    </div>
  );
}

function Row({
  icon,
  title,
  schedule,
  at,
  atTitle,
  meta,
  body,
  onClick,
  trailing,
  active,
}: {
  icon: ReactNode;
  title: ReactNode;
  /** When it runs, for a scheduled job: marks the title with a clock. */
  schedule?: string;
  at?: string | null;
  atTitle?: string;
  meta?: ReactNode;
  body?: ReactNode;
  onClick?: () => void;
  trailing?: ReactNode;
  active?: boolean;
}): ReactElement {
  const t = useT();
  return (
    <div
      className={cn(
        "group/row relative flex rounded-2xl transition-colors",
        active ? "bg-muted" : onClick && "hover:bg-muted/60",
      )}
    >
      <button
        type="button"
        onClick={onClick}
        disabled={!onClick}
        aria-current={active || undefined}
        className="flex min-w-0 flex-1 cursor-pointer items-center gap-3 rounded-2xl px-2.5 py-2 text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-default"
      >
        <span
          className={cn(
            "flex size-9 shrink-0 items-center justify-center rounded-full text-foreground/80",
            active ? "bg-background" : "bg-muted",
          )}
        >
          {icon}
        </span>
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="flex min-w-0 items-baseline gap-3">
            <span className="flex min-w-0 flex-1 items-center gap-1.5 text-sm font-medium text-foreground">
              <span className="truncate">{title}</span>
              {schedule ? (
                <span
                  role="img"
                  aria-label={`${t("scheduledTasks.title")}: ${schedule}`}
                  title={schedule}
                  className="shrink-0 text-muted-foreground"
                  data-claw-scheduled=""
                >
                  <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-3.5" />
                </span>
              ) : null}
            </span>
            {at ? (
              <span
                className={cn(
                  "shrink-0 text-ui-12 text-muted-foreground tabular-nums transition-opacity",
                  trailing && "group-focus-within/row:opacity-0 group-hover/row:opacity-0 [@media(hover:none)]:mr-7 [@media(hover:none)]:opacity-100!",
                )}
                title={atTitle}
              >
                {at}
              </span>
            ) : null}
          </span>
          {meta ? <span className="truncate text-ui-12 text-muted-foreground">{meta}</span> : null}
          {body ? <span className="line-clamp-2 text-ui-12 text-muted-foreground">{body}</span> : null}
        </span>
      </button>
      {trailing}
    </div>
  );
}

function Empty({ children }: { children: ReactNode }): ReactElement {
  return <p className="px-5 py-10 text-center text-ui-13 text-muted-foreground">{children}</p>;
}

function ActivityList({ filter }: { filter: Filter }): ReactElement {
  const t = useT();
  const approvals = useClawStore((state) => state.status?.approvals);
  const jobsRunning = useClawStore((state) => state.status?.jobs_running.length ?? 0);
  const { openConversation } = useClawView();
  const when = useWhen();
  const jobSchedule = useJobSchedule();
  const [jobs, setJobs] = useState<ClawJobs | null>(null);
  const load = useCallback(() => {
    getClawJobs().then(setJobs, () => setJobs((previous) => previous));
  }, []);
  useEffect(() => {
    load();
    return onClawEffect((effect) => {
      if (effect.kind === "jobsChanged" || effect.kind === "turnFinished") load();
    });
  }, [load]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a job starting or ending is the refetch trigger.
  useEffect(() => load(), [jobsRunning, load]);
  const open = (approvals ?? []).filter((approval) => approval.outcome === null);
  const items: { key: string; job: ClawJob | null; run: ClawRun | null; title: string; at: number }[] = [];
  for (const job of jobs?.jobs ?? []) {
    const run = job.last_run;
    items.push({ key: job.slug, job, run, title: jobTitle(job.slug), at: run?.started_at ?? 0 });
  }
  if (jobs?.heartbeat.last_run) {
    items.push({
      key: "heartbeat",
      job: null,
      run: jobs.heartbeat.last_run,
      title: t("claw.jobs.heartbeat"),
      at: jobs.heartbeat.last_run.started_at ?? 0,
    });
  }
  items.sort((a, b) => b.at - a.at);
  const kindOf = (item: (typeof items)[number]): FilterKind =>
    item.job?.running
      ? "progress"
      : item.run?.status === "failed" || (item.job?.failures ?? 0) > 0
        ? "attention"
        : item.run?.status === "running" || item.run?.status === "queued"
          ? "progress"
          : "completed";
  const shownItems = filter.hideScheduled
    ? []
    : items.filter((item) => filter.kind === null || kindOf(item) === filter.kind);
  const shownApprovals = filter.kind === null || filter.kind === "attention" ? open : [];
  if (shownApprovals.length === 0 && shownItems.length === 0) {
    return jobs === null ? <Spinner className="mx-auto my-10 size-4" /> : <Empty>{t("claw.panel.empty")}</Empty>;
  }
  return (
    <div className={LIST} data-claw-activity="">
      {shownApprovals.map((approval) => (
        <ApprovalItem key={approval.key} approval={approval} />
      ))}
      {shownItems.map((item) => {
        const running = item.job?.running ?? null;
        const run = item.run;
        const thread = running?.thread_id ?? run?.thread_id ?? null;
        const failed = run?.status === "failed";
        return (
          <Row
            key={item.key}
            icon={<TopicIcon text={`${item.title} ${item.job?.title ?? ""}`} fallback={item.job ? "⚙️" : "💓"} />}
            title={item.title}
            schedule={
              item.job
                ? jobSchedule(item.job.spec)
                : t("claw.jobs.everyMinutes", { minutes: jobs?.heartbeat.every_minutes ?? 0 })
            }
            at={!running && run?.started_at ? when(run.started_at) : null}
            meta={
              running ? (
                <span className="text-amber-600 dark:text-amber-400">{t("claw.jobs.outcome.running")}</span>
              ) : run ? (
                <span className={cn(failed && "text-destructive", verdictDot(run) === "bg-primary" && "text-primary")}>
                  {outcomeLabel(run, t, when)}
                </span>
              ) : (
                item.job && jobSchedule(item.job.spec)
              )
            }
            body={run?.message ?? item.job?.title ?? undefined}
            onClick={thread ? () => openConversation(thread) : undefined}
          />
        );
      })}
    </div>
  );
}

const GROUPS: [ConversationGroup, TranslationKey][] = [
  ["today", "library.chats.groups.today"],
  ["yesterday", "library.chats.groups.yesterday"],
  ["week", "library.chats.groups.week"],
  ["month", "library.chats.groups.month"],
  ["older", "shell.search.when.older"],
];

function ConversationList({ filter }: { filter: ChatFilter }): ReactElement {
  const t = useT();
  const current = useClawStore((state) => state.status?.thread_id ?? null);
  const { conversation, openConversation } = useClawView();
  const [items, setItems] = useState<ClawConversation[] | null>(null);
  const [failed, setFailed] = useState(false);
  // The generation travels with the cursor, so a page asked for while the list refetches is dropped.
  const [nextPage, setNextPage] = useState<{ cursor: string; ticket: number } | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  const [moreFailed, setMoreFailed] = useState(false);
  const [sentinel, setSentinel] = useState<HTMLDivElement | null>(null);
  const generation = useRef(0);
  const [deleting, setDeleting] = useState<ClawConversation | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a new current conversation is the refetch trigger.
  useEffect(() => {
    const ticket = ++generation.current;
    listClawConversations().then(
      (result) => {
        if (ticket !== generation.current) return;
        setItems(result.items);
        setNextPage(result.next_cursor ? { cursor: result.next_cursor, ticket } : null);
        setFailed(false);
        setMoreFailed(false);
        setLoadingMore(false);
      },
      () => {
        if (ticket === generation.current) setFailed(true);
      },
    );
  }, [current]);
  // A new observer after each page: one does not fire again while the end stays in view.
  useEffect(() => {
    if (!sentinel || !nextPage || loadingMore || moreFailed) return;
    const { cursor, ticket } = nextPage;
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        setLoadingMore(true);
        listClawConversations(cursor).then(
          (result) => {
            if (ticket !== generation.current) return;
            setItems((previous) => {
              const seen = new Set((previous ?? []).map((item) => item.thread_id));
              return [...(previous ?? []), ...result.items.filter((item) => !seen.has(item.thread_id))];
            });
            setNextPage(result.next_cursor ? { cursor: result.next_cursor, ticket } : null);
            setLoadingMore(false);
          },
          () => {
            if (ticket !== generation.current) return;
            setMoreFailed(true);
            setLoadingMore(false);
          },
        );
      },
      { root: sentinel.closest("[data-claw-panel-scroll]"), rootMargin: "0px 0px 200px 0px" },
    );
    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [sentinel, nextPage, loadingMore, moreFailed]);
  const shown = conversation ?? current;
  const confirmDelete = () => {
    const target = deleting;
    setDeleting(null);
    if (!target) return;
    deleteClawConversation(target.thread_id).then(
      () => {
        // The cursor is the last loaded row's own key, so a row taken out does not move later pages.
        setItems((previous) => previous?.filter((item) => item.thread_id !== target.thread_id) ?? null);
        if (conversation === target.thread_id) openConversation(null);
      },
      (error: unknown) =>
        toast.error(t("claw.conversations.deleteFailed"), {
          description: error instanceof Error ? error.message : String(error),
        }),
    );
  };
  if (failed) return <Empty>{t("claw.conversations.loadFailed")}</Empty>;
  if (items === null) return <Spinner className="mx-auto my-10 size-4" />;
  const inRange = (item: ClawConversation) => {
    const group = conversationGroup(item.created_at);
    return filter.range === null || (group !== "older" && (group !== "month" || filter.range === "month"));
  };
  const row = (item: ClawConversation) => {
    const isCurrent = item.thread_id === current;
    const title = conversationTitle(item);
    return (
      <Row
        key={item.thread_id}
        active={item.thread_id === shown}
        icon={<TopicIcon text={`${item.title ?? ""} ${item.opening ?? ""}`} fallback="💬" />}
        title={title ?? t(isCurrent ? "claw.actions.new" : "shell.search.untitledChat")}
        at={conversationStamp(item.created_at)}
        atTitle={conversationWhen(item.created_at, t)}
        meta={isCurrent ? <span className="text-primary">{t("claw.conversations.current")}</span> : undefined}
        onClick={() => openConversation(isCurrent ? null : item.thread_id)}
        trailing={
          isCurrent ? null : (
            <button
              type="button"
              aria-label={t("claw.conversations.delete")}
              title={t("claw.conversations.delete")}
              onClick={() => setDeleting(item)}
              data-claw-conversation-delete=""
              className="absolute inset-y-0 right-2 my-auto flex size-7 cursor-pointer items-center justify-center rounded-full text-muted-foreground opacity-0 transition hover:bg-background hover:text-destructive group-focus-within/row:opacity-100 group-hover/row:opacity-100 [@media(hover:none)]:opacity-100"
            >
              <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-3.5" />
            </button>
          )
        }
      />
    );
  };
  const now = items.find((item) => item.thread_id === current);
  const past = items.filter(
    (item) =>
      item.thread_id !== current && inRange(item) && !(filter.hideUntitled && conversationTitle(item) === null),
  );
  const groups = GROUPS.map(([group, label]) => ({
    label,
    rows: past.filter((item) => conversationGroup(item.created_at) === group),
  })).filter(({ rows }) => rows.length > 0);
  // Newest first, so once the last loaded one is out of range the rest are too.
  const more = nextPage !== null && items.length > 0 && inRange(items[items.length - 1]);
  return (
    <>
      <div className={LIST} data-claw-conversation-list="">
        {now ? row(now) : null}
        {groups.map(({ label, rows }) => (
          <section key={label} className="flex flex-col gap-0.5">
            <h3 className="px-2.5 pt-4 pb-1 text-ui-12 font-medium text-muted-foreground">{t(label)}</h3>
            {rows.map(row)}
          </section>
        ))}
        {past.length === 0 && !more ? (
          <Empty>{t(items.length > 1 ? "shell.commandPalette.noResults" : "claw.panel.empty")}</Empty>
        ) : null}
      </div>
      {more && !moreFailed ? (
        <div ref={setSentinel} aria-hidden={true} className="flex justify-center">
          {loadingMore ? <Spinner className="my-3 size-4" /> : <span className="h-px" />}
        </div>
      ) : null}
      {moreFailed ? (
        <p className="flex items-center justify-center gap-2 px-5 py-3 text-ui-13 text-muted-foreground">
          {t("claw.conversations.loadFailed")}
          <button
            type="button"
            onClick={() => setMoreFailed(false)}
            className="cursor-pointer font-medium text-foreground hover:underline"
          >
            {t("picker.retry")}
          </button>
        </p>
      ) : null}
      <ConfirmDestructiveDialog
        open={deleting !== null}
        onOpenChange={(next) => (next ? undefined : setDeleting(null))}
        title={t("claw.conversations.delete")}
        description={t("claw.conversations.deleteBody", {
          when: deleting ? conversationWhen(deleting.created_at, t) : "",
        })}
        confirmLabel={t("common.delete")}
        onConfirm={confirmDelete}
      />
    </>
  );
}
