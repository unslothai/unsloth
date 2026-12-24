// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Clock01Icon, LeftToRightListBulletIcon, Settings01Icon, BlockGameIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type CSSProperties, type ReactElement, type ReactNode, Suspense, isValidElement, lazy, useCallback, useEffect, useRef, useState } from "react";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { SegmentedPill } from "@/components/segmented-control";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { Spinner } from "@/components/ui/spinner";
import { CLAW_PANEL_WIDTH_MIN, clampClawPanelWidth, useClawPanelWidth } from "@/hooks/use-claw-panel-width";
import { formatTokenCount, formatTokenCountFull, useChatPreferencesStore } from "@/features/chat";
import { isMobileViewport, useIsMobile } from "@/hooks/use-mobile";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { CARD_FILL } from "../settings/settings-ui";
import { saveClawSummaryOpen } from "../api";
import type { ClawTab } from "../claw-search";
import { keepPanelOpen, useClawStore } from "../store";
import { ClawActivityPane } from "./claw-activity";
import { ApprovalItem } from "./claw-approval-item";
import { clawRunState, modelLabel } from "./claw-state";
import { ClawAvatarEditor, ClawAvatarImage, ClawNameField } from "./claw-avatar";
import { ClockOffIcon, FilterLinesIcon, SummaryIcon } from "./summary-icon";
import type { TaskFilter, TaskFilterStatus } from "./activity-tasks";
import { ClawTaskPage } from "./claw-task";
import { uncoverPanel, useSummaryCovered, useSummaryPops } from "./panel-room";
import { useClawView } from "./use-claw-view";
import { showTask, useShownTask } from "./use-tasks";

const ClawJobsPane = lazy(() =>
  import("../jobs/claw-jobs-pane").then((module) => ({ default: module.ClawJobsPane })),
);
const ClawLibraryPane = lazy(() =>
  import("../settings/claw-library-pane").then((module) => ({ default: module.ClawLibraryPane })),
);
const ClawMemoryPane = lazy(() =>
  import("../memory/claw-memory-pane").then((module) => ({ default: module.ClawMemoryPane })),
);
const ClawSettingsPane = lazy(() =>
  import("../settings/claw-settings-pane").then((module) => ({ default: module.ClawSettingsPane })),
);


type PanelTab = "activity" | "jobs" | "library" | "settings";

const DOT: Record<string, string> = {
  running: "bg-primary",
  starting: "bg-amber-500 animate-pulse",
  stopped: "bg-muted-foreground/60",
  error: "bg-destructive",
};

export function setClawPanelOpen(open: boolean): void {
  // On a phone it covers the chat: closed until asked for, and not the choice kept for a desktop.
  if (isMobileViewport()) {
    useClawStore.setState({ phonePanelOpen: open });
    return;
  }
  const changed = useClawStore.getState().panelOpen !== open;
  useClawStore.setState({ panelOpen: open, panelChosen: true });
  if (changed) void saveClawSummaryOpen(open).catch(() => undefined);
  keepPanelOpen(open);
}

export function ClawAvatar({ size, badge = true }: { size: "sm" | "lg"; badge?: boolean }): ReactElement {
  const status = useClawStore((state) => state.status);
  const state = clawRunState(status, null);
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
  if (!useClawStore.getState().summaryPopup) setClawPanelOpen(true);
}

export function useOpenPanel(): (tab: PanelTab) => void {
  const { setPane } = useClawView();
  return useCallback(
    (tab: PanelTab) => {
      askForPanel();
      showTask(null);
      setPane(tab === "activity" ? "chat" : tab);
    },
    [setPane],
  );
}

type VisibleTab = "activity" | "library" | "settings";

const VISIBLE_TABS: readonly VisibleTab[] = ["activity", "library", "settings"];
const TAB_ICONS: Record<VisibleTab, IconSvgElement> = {
  activity: LeftToRightListBulletIcon,
  library: BlockGameIcon,
  settings: Settings01Icon,
};
const TAB_OF: Record<ClawTab, VisibleTab> = {
  chat: "activity",
  jobs: "activity",
  library: "library",
  memory: "library",
  settings: "settings",
};

const panelIconButton = (className?: string) =>
  cn(HEADER_ICON_BUTTON, "size-[calc(34px*var(--ui-space-scale,1))]! rounded-full", className);
// Not on the whole panel: its Summary button must stay exactly where the chat header shows it.
const SLIDE_IN = "animate-in fade-in slide-in-from-right-8 duration-200";
const PANEL_ICON = "size-[calc(var(--icon-size)*1.15)]";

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

function ActivityFilterMenu({
  value,
  onChange,
}: { value: TaskFilter; onChange: (next: TaskFilter) => void }): ReactElement {
  const t = useT();
  const { status, hideScheduled } = value;
  const statuses: [TaskFilterStatus, TranslationKey][] = [
    ["progress", "claw.panel.inProgress"],
    ["attention", "claw.panel.needsAttention"],
    ["completed", "claw.panel.completed"],
  ];
  return (
    <FilterMenu id="activity" active={status !== null || hideScheduled}>
      {statuses.map(([option, label]) => (
        <DropdownMenuCheckboxItem
          key={option}
          checked={status === option}
          onCheckedChange={(checked) => onChange({ ...value, status: checked ? option : null })}
          data-claw-filter-status={option}
        >
          {t(label)}
        </DropdownMenuCheckboxItem>
      ))}
      <DropdownMenuSeparator />
      <DropdownMenuItem
        className="justify-between"
        onSelect={() => onChange({ ...value, hideScheduled: !hideScheduled })}
        data-claw-hide-scheduled=""
      >
        {t(hideScheduled ? "claw.panel.showScheduled" : "claw.panel.hideScheduled")}
        <HugeiconsIcon icon={hideScheduled ? Clock01Icon : ClockOffIcon} strokeWidth={1.75} className="size-4" />
      </DropdownMenuItem>
    </FilterMenu>
  );
}

function NeedsYou(): ReactElement | null {
  const t = useT();
  const { openSettings } = useClawView();
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const approvals = useClawStore((state) => state.status?.approvals);
  const open = (approvals ?? []).filter((approval) => approval.outcome === null);
  if (open.length === 0) return null;
  const change = t("claw.approvals.change", { name });
  return (
    <section
      className={cn("mx-5 mb-3 flex max-h-[45%] shrink-0 flex-col overflow-hidden rounded-[20px]", CARD_FILL)}
      data-claw-needs-you=""
    >
      <header className="flex items-center gap-2 pt-2.5 pr-2.5 pl-4">
        <span aria-hidden={true} className="size-1.5 rounded-full bg-amber-500" />
        <h2 className="flex-1 text-ui-13 font-medium text-muted-foreground">
          {t("claw.approvals.needsYou")}
          {open.length > 1 ? <span className="ml-1.5 font-normal tabular-nums">{open.length}</span> : null}
        </h2>
        <TooltipIconButton
          tooltip={change}
          aria-label={change}
          onClick={() => openSettings("approvals")}
          className="size-7 rounded-full text-muted-foreground hover:text-foreground"
          data-claw-change-approvals=""
        >
          <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-3.5" />
        </TooltipIconButton>
      </header>
      <div className="hover-scrollbar min-h-0 divide-y divide-border/60 overflow-y-auto px-4 pb-4">
        {open.map((approval) => (
          <ApprovalItem key={approval.key} approval={approval} />
        ))}
      </div>
    </section>
  );
}

export function useTogglePanel(): { shown: boolean; popup: boolean; toggle: () => void } {
  const mobile = useIsMobile();
  const panelOpen = useClawStore((state) => (mobile ? state.phonePanelOpen : state.panelOpen));
  const { pane, setPane } = useClawView();
  const covered = useSummaryCovered();
  const pops = useSummaryPops();
  const popupOpen = useClawStore((state) => state.summaryPopup);
  const shown = !covered && (pops ? popupOpen : panelOpen || pane !== "chat");
  const toggle = useCallback(() => {
    if (shown) {
      if (pops) useClawStore.setState({ summaryPopup: false });
      else setClawPanelOpen(false);
      if (pane !== "chat") setPane("chat");
    } else {
      askForPanel();
    }
  }, [shown, pops, pane, setPane]);
  return { shown, popup: shown && pops, toggle };
}

export function SummaryToggle(): ReactElement {
  const t = useT();
  const { shown, toggle } = useTogglePanel();
  return (
    <button
      type="button"
      className={panelIconButton("aria-pressed:bg-nav-surface-hover")}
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
  const openPanel = useOpenPanel();
  const visible = TAB_OF[pane];
  const task = useShownTask();
  const labels: Record<VisibleTab, string> = {
    activity: t("claw.panel.activity"),
    library: t("claw.tabs.library"),
    settings: t("claw.tabs.settings"),
  };
  const [filter, setFilter] = useState<TaskFilter>({ status: null, hideScheduled: false });
  const [query, setQuery] = useState("");
  const asideRef = useRef<HTMLElement>(null);
  const { popup, toggle } = useTogglePanel();
  useEffect(() => {
    if (!popup) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const typing = event.target instanceof Element && event.target.closest("input, textarea, [contenteditable='true']");
      if (event.key === "Escape" && !event.defaultPrevented && !typing) toggle();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [popup, toggle]);
  const { width, max, scale, stored, setWidth, resetWidth } = useClawPanelWidth();
  return (
    <aside
      ref={asideRef}
      style={{ "--claw-panel-width": `${width * scale}px` } as CSSProperties}
      className={cn(
        "z-[45] flex min-h-0 w-(--claw-panel-width) flex-col bg-background",
        popup
          ? "absolute top-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px)+4px)] right-3 bottom-3 max-w-[calc(100%-1.5rem)] animate-in fade-in zoom-in-95 origin-top-right overflow-hidden rounded-[24px] border border-border/40 shadow-xl duration-150"
          : "relative h-full shrink-0 border-l border-border dark:border-border/60 max-md:absolute max-md:inset-0 max-md:z-50 max-md:w-full max-md:border-l-0",
      )}
      data-claw-summary-popup={popup || undefined}
      data-claw-panel={pane === "chat" ? "activity" : pane}
    >
      {popup ? null : (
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
      )}
      {task ? (
        <ClawTaskPage key={task} task={task} toggle={popup ? null : <SummaryToggle />} notice={<NeedsYou />} />
      ) : (
      <>
      {popup ? (
        <div className={cn("h-4 shrink-0", pane === "chat" && "[&>button]:absolute [&>button]:top-3 [&>button]:left-3 [&>button]:z-10")}>
          {pane === "chat" ? <ActivityFilterMenu value={filter} onChange={setFilter} /> : null}
        </div>
      ) : (
      <div className="flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start justify-between pt-[var(--studio-chat-header-padding-top,11px)] pr-[calc(var(--thread-scrollbar-gutter,10px)+0.5rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))] pl-[calc(0.75rem*var(--ui-space-scale,1))] [&>*]:flex [&>*]:h-[var(--studio-chat-control-height,34px)] [&>*]:items-center">
        <span>{pane === "chat" ? <ActivityFilterMenu value={filter} onChange={setFilter} /> : null}</span>
        <span>
          <SummaryToggle />
        </span>
      </div>
      )}
      <div className={cn("shrink-0", !popup && SLIDE_IN)}>
        <ClawIdentity showMeter={showMeter} />
        <Tabs
          value={visible}
          onValueChange={(value) => openPanel(value as VisibleTab)}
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
                      <HugeiconsIcon icon={TAB_ICONS[value]} strokeWidth={1.75} className="size-icon" />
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
      <NeedsYou />
      <div className={cn("relative flex min-h-0 flex-1 flex-col overflow-y-auto", !popup && SLIDE_IN)} data-claw-panel-scroll="">
        <div aria-hidden={true} className="pointer-events-none sticky top-0 z-10 -mb-1 h-3 shrink-0 bg-gradient-to-b from-background to-transparent" data-claw-panel-fade="" />
        {pane === "chat" ? (
          <ClawActivityPane filter={filter} query={query} onQuery={setQuery} />
        ) : (
          <Suspense fallback={<Spinner className="mx-auto my-10 size-4" />}>
            <div
              className="flex flex-1 flex-col pt-3 [&_[data-claw-pane]]:px-5"
            >
              {pane === "jobs" ? (
                <ClawJobsPane />
              ) : pane === "library" ? (
                <ClawLibraryPane />
              ) : pane === "memory" ? (
                <ClawMemoryPane />
              ) : (
                <ClawSettingsPane />
              )}
            </div>
          </Suspense>
        )}
      </div>
      </>
      )}
    </aside>
  );
}

function ClawIdentity({ showMeter }: { showMeter: boolean }): ReactElement {
  const t = useT();
  const [editingName, setEditingName] = useState(false);
  const status = useClawStore((state) => state.status);
  const connection = useClawStore((state) => state.connection);
  const { openSettings } = useClawView();
  const state = clawRunState(status, null);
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
