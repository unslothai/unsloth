// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  ArrowLeft01Icon,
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
import { FileGlyph } from "@/lib/file-icon";
import { cn } from "@/lib/utils";
import { deleteClawConversation, getClawJobs, listClawConversations, listClawFiles } from "../api";
import { outcomeLabel, useWhen, verdictDot } from "../jobs/run-labels";
import { CLAW_PANEL_KEY, onClawEffect, useClawStore } from "../store";
import type { ClawConversation, ClawJob, ClawJobs, ClawMemoryFile, ClawRun } from "../types";
import { ApprovalItem } from "./claw-approval-item";
import { conversationTitle, conversationWhen } from "./conversation-labels";
import { clawRunState, modelLabel } from "./claw-state";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { ClawAvatarEditor, ClawAvatarImage, ClawNameField } from "./claw-avatar";
import { FilterLinesIcon, SummaryIcon } from "./summary-icon";
import { TopicIcon } from "./topic-icon";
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
const LIST = "flex flex-col divide-y divide-border/60 px-5";

export function setClawPanelOpen(open: boolean): void {
  useClawStore.setState({ panelOpen: open });
  try {
    localStorage.setItem(CLAW_PANEL_KEY, open ? "1" : "0");
  } catch {
    // Private mode: the choice lasts for this page only.
  }
}

/** Status dot and approvals count on the sloth, shared by the header and the panel. */
export function ClawAvatar({ size, badge = true }: { size: "sm" | "lg"; badge?: boolean }): ReactElement {
  const status = useClawStore((state) => state.status);
  const { busy } = useClawLifecycle();
  const state = clawRunState(status, busy);
  const waiting = (status?.approvals ?? []).filter((approval) => approval.outcome === null).length;
  return (
    <span className={cn("relative block shrink-0", size === "sm" ? "size-12" : "size-20")}>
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

/** Opens the panel on a tab; Jobs, Memory and Settings ride the URL's pane so links to them keep working. */
export function useOpenPanel(): (tab: PanelTab) => void {
  const { setPane } = useClawView();
  return useCallback(
    (tab: PanelTab) => {
      setClawPanelOpen(true);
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

/** Memory and Settings share one Settings tab; their panes stay apart in the URL so old links land. */
type VisibleTab = "activity" | "chats" | "jobs" | "customize";

const VISIBLE_TABS: readonly VisibleTab[] = ["activity", "chats", "jobs", "customize"];
const TAB_ICONS: Record<VisibleTab, typeof BellIcon> = {
  activity: BellIcon,
  chats: MessageCircleIcon,
  jobs: Clock01Icon,
  customize: Settings01Icon,
};

type FilterKind = "progress" | "attention" | "completed";
type Filter = { kind: FilterKind | null; hideScheduled: boolean };

function ActivityFilter({ value, onChange }: { value: Filter; onChange: (next: Filter) => void }): ReactElement {
  const t = useT();
  const active = value.kind !== null || value.hideScheduled;
  const kinds: [FilterKind, TranslationKey][] = [
    ["progress", "claw.panel.inProgress"],
    ["attention", "claw.panel.attention"],
    ["completed", "claw.panel.completed"],
  ];
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          className={cn(HEADER_ICON_BUTTON, "relative rounded-full aria-expanded:bg-nav-surface-hover")}
          aria-label={t("claw.panel.filterBy")}
          title={t("claw.panel.filterBy")}
          data-claw-activity-filter=""
        >
          <HugeiconsIcon icon={FilterLinesIcon} strokeWidth={1.75} className="size-icon" />
          {active ? <span className="absolute top-0.5 right-0.5 size-2 rounded-full bg-primary ring-2 ring-background" /> : null}
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="menu-soft-surface w-56 rounded-2xl border-0 ring-0">
        <DropdownMenuLabel className="text-ui-12 font-normal text-muted-foreground">{t("claw.panel.filterBy")}</DropdownMenuLabel>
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
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** Opens or closes the panel; closing also leaves Jobs, Memory and Settings for plain chat. */
export function useTogglePanel(): { shown: boolean; toggle: () => void } {
  const panelOpen = useClawStore((state) => state.panelOpen);
  const { pane, setPane } = useClawView();
  const shown = panelOpen || pane !== "chat";
  const toggle = useCallback(() => {
    if (shown) {
      setClawPanelOpen(false);
      if (pane !== "chat") setPane("chat");
    } else {
      setClawPanelOpen(true);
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
      className={cn(HEADER_ICON_BUTTON, "rounded-full")}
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
  const asideRef = useRef<HTMLElement>(null);
  const { toggle } = useTogglePanel();
  const { width, max, scale, stored, setWidth, resetWidth } = useClawPanelWidth();
  return (
    <aside
      ref={asideRef}
      style={{ "--claw-panel-width": `${width * scale}px` } as CSSProperties}
      className="relative z-[45] flex h-full min-h-0 w-(--claw-panel-width) shrink-0 animate-in fade-in slide-in-from-right-8 flex-col border-l border-border/60 bg-background duration-200 max-md:absolute max-md:inset-0 max-md:z-50 max-md:w-full max-md:border-l-0"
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
      <div className="flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start justify-between pt-[var(--studio-chat-header-padding-top,11px)] pr-[calc(0.5rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))] pl-[calc(0.75rem*var(--ui-space-scale,1))] [&>*]:flex [&>*]:h-[var(--studio-chat-control-height,34px)] [&>*]:items-center">
        {tab === "activity" ? <ActivityFilter value={filter} onChange={setFilter} /> : <span />}
        <SummaryToggle />
      </div>
      <div className="shrink-0">
        <ClawIdentity showMeter={showMeter} />
        <Tabs
          value={visible}
          onValueChange={(value) => openPanel(value === "customize" ? "settings" : (value as Exclude<VisibleTab, "customize">))}
          className="mx-5 mt-5 mb-3 flex shrink-0 items-center"
        >
          <TabsList
            unstyled={true}
            aria-label={t("claw.tabs.label")}
            className="hub-tab-toggle relative gap-1 rounded-2xl p-1"
          >
            {VISIBLE_TABS.map((value) => (
              <TabsTrigger
                key={value}
                value={value}
                indicator={<SegmentedPill group="claw-panel-tabs" className="rounded-xl" />}
                className="h-auto flex-none cursor-pointer rounded-xl border-0 p-0"
                data-claw-tab={value}
              >
                <Tooltip>
                  <TooltipTrigger asChild={true}>
                    <span className="flex h-9 w-13 items-center justify-center">
                      <span className="relative flex">
                        <HugeiconsIcon
                          icon={TAB_ICONS[value]}
                          strokeWidth={value === visible ? 2 : 1.75}
                          className="size-[calc(var(--icon-size)*1.1)]"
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
                  <TooltipContent side="bottom">{labels[value]}</TooltipContent>
                </Tooltip>
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
      </div>
      <div className="relative flex min-h-0 flex-1 flex-col overflow-y-auto" data-claw-panel-scroll="">
        <div aria-hidden={true} className="pointer-events-none sticky top-0 z-10 -mb-6 h-6 shrink-0 bg-gradient-to-b from-background to-transparent" />
        {tab === "activity" ? (
          <ActivityList filter={filter} />
        ) : tab === "chats" ? (
          <ConversationList />
        ) : (
          <Suspense fallback={<Spinner className="mx-auto my-10 size-4" />}>
            <div
              className={cn(
                "flex flex-1 flex-col pt-3 [&_[data-claw-pane]]:px-5",
                tab === "memory" && "min-h-[calc(24rem*var(--ui-space-scale,1))]",
              )}
            >
              {tab === "jobs" ? (
                <ClawJobsPane />
              ) : tab === "memory" ? (
                <>
                  <button
                    type="button"
                    onClick={() => openPanel("settings")}
                    className="mb-2 ml-4 flex w-fit cursor-pointer items-center gap-1 rounded-full py-1 pr-2.5 pl-1.5 text-ui-13 text-muted-foreground transition-colors hover:bg-nav-surface-hover hover:text-foreground"
                    data-claw-customize-back=""
                  >
                    <HugeiconsIcon icon={ArrowLeft01Icon} strokeWidth={2} className="size-4" />
                    {t("claw.tabs.settings")}
                  </button>
                  <ClawMemoryPane />
                </>
              ) : (
                <>
                  <MemoryFiles onOpen={() => openPanel("memory")} />
                  <ClawSettingsPane />
                </>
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
      <span className="relative">
        <ClawAvatar size="lg" badge={false} />
        <ClawAvatarEditor name={name} />
      </span>
      {editingName ? (
        <ClawNameField name={name} onDone={() => setEditingName(false)} />
      ) : (
        <button
          type="button"
          onClick={() => setEditingName(true)}
          className="mt-3 cursor-text rounded-full px-2 font-heading text-ui-20 font-semibold tracking-[-0.02em] transition-colors hover:bg-nav-surface-hover"
          title={t("claw.avatar.editName")}
        >
          {name}
        </button>
      )}
      <div className="mt-1 flex flex-wrap items-center justify-center gap-x-2 text-ui-12 text-muted-foreground">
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
  meta,
  body,
  onClick,
  trailing,
  active,
}: {
  icon: ReactNode;
  title: ReactNode;
  meta?: ReactNode;
  body?: ReactNode;
  onClick?: () => void;
  trailing?: ReactNode;
  active?: boolean;
}): ReactElement {
  return (
    <div className="group/row relative flex gap-3 py-3.5">
      <span className="flex size-10 shrink-0 items-center justify-center rounded-xl bg-muted text-foreground/80">{icon}</span>
      <button
        type="button"
        onClick={onClick}
        className="flex min-w-0 flex-1 cursor-pointer flex-col gap-0.5 text-left focus-visible:outline-none"
      >
        <span className={cn("truncate text-ui-14 font-medium text-foreground", active && "text-primary")}>{title}</span>
        {meta ? <span className="truncate text-ui-12 text-muted-foreground">{meta}</span> : null}
        {body ? <span className="line-clamp-2 text-ui-13 text-muted-foreground">{body}</span> : null}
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
    items.push({ key: job.slug, job, run, title: job.slug, at: run?.started_at ?? 0 });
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
            meta={
              running ? (
                <span className="text-amber-600 dark:text-amber-400">{t("claw.jobs.outcome.running")}</span>
              ) : run ? (
                <>
                  <span className={cn(failed && "text-destructive", verdictDot(run) === "bg-primary" && "text-primary")}>
                    {outcomeLabel(run, t, when)}
                  </span>
                  {run.started_at ? ` · ${when(run.started_at)}` : null}
                </>
              ) : (
                item.job?.schedule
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

function ConversationList(): ReactElement {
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
  const sorted = [...items].sort((a, b) => (a.thread_id === current ? -1 : b.thread_id === current ? 1 : 0));
  return (
    <>
      <div className={LIST} data-claw-conversation-list="">
        {sorted.map((item) => {
          const isCurrent = item.thread_id === current;
          const title = conversationTitle(item);
          const started = conversationWhen(item.created_at, t);
          return (
            <Row
              key={item.thread_id}
              active={item.thread_id === shown}
              icon={<TopicIcon text={`${item.title ?? ""} ${item.opening ?? ""}`} fallback="💬" />}
              title={title ?? (isCurrent ? t("claw.conversations.current") : started)}
              meta={isCurrent ? (title ? `${t("claw.conversations.current")} · ${started}` : started) : title ? started : undefined}
              onClick={() => openConversation(isCurrent ? null : item.thread_id)}
              trailing={
                isCurrent ? null : (
                  <button
                    type="button"
                    aria-label={t("claw.conversations.delete")}
                    title={t("claw.conversations.delete")}
                    onClick={() => setDeleting(item)}
                    data-claw-conversation-delete=""
                    className="flex size-7 shrink-0 cursor-pointer items-center justify-center self-center rounded-full text-muted-foreground opacity-0 transition hover:bg-muted hover:text-destructive group-hover/row:opacity-100 focus-visible:opacity-100 [@media(hover:none)]:opacity-100"
                  >
                    <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-3.5" />
                  </button>
                )
              }
            />
          );
        })}
      </div>
      {nextPage && !moreFailed ? (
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

// Kept apart from the pane module, which loads lazily; the editor's own list uses the same keys.
const MEMORY_DESCRIPTIONS: Record<string, string> = {
  "IDENTITY.md": "identity",
  "SOUL.md": "soul",
  "USER.md": "user",
  "AGENTS.md": "agents",
  "TOOLS.md": "tools",
  "MEMORY.md": "memory",
  "HEARTBEAT.md": "heartbeat",
};

/** The memory files at the top of Customize; one opens in the editor. */
function MemoryFiles({ onOpen }: { onOpen: () => void }): ReactElement | null {
  const t = useT();
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const [files, setFiles] = useState<ClawMemoryFile[] | null>(null);
  useEffect(() => {
    listClawFiles().then(
      (result) => setFiles(result.files),
      () => setFiles([]),
    );
  }, []);
  if (!files || files.length === 0) return null;
  return (
    <section className="mb-6 flex flex-col px-5" data-claw-memory-files="">
      <h2 className="text-ui-15 font-semibold text-foreground">{t("claw.memory.title")}</h2>
      <p className="text-ui-13 text-muted-foreground">{t("claw.memory.hint", { name })}</p>
      <div className="mt-2 flex flex-col divide-y divide-border/60">
        {files.map((file) => {
          const key = MEMORY_DESCRIPTIONS[file.name];
          return (
            <Row
              key={file.name}
              icon={<FileGlyph strokeWidth={1.75} className="size-4.5" />}
              title={file.name}
              meta={key ? t(`claw.memory.descriptions.${key}` as TranslationKey) : undefined}
              onClick={() => {
                useClawStore.setState({ memoryFile: file.name });
                onOpen();
              }}
            />
          );
        })}
      </div>
    </section>
  );
}
