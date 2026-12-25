// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useBrowserStore } from "@/features/browser";
import { triggerShortcut } from "@/features/settings";
import { type LearnedMemory, requestLearnedMemory } from "@/features/settings/api/learned-memory";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { ProjectIcon } from "@/lib/project-icon";
import { toast } from "@/lib/toast";
import { type TranslationKey, useT } from "@/i18n";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { openExternalLink, openLink } from "@/lib/open-link";
import { MenuTickIcon } from "@/lib/tick-icon";
import { titleWhenCut } from "@/lib/title-when-cut";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  Attachment01Icon,
  CheckListIcon,
  CheckmarkCircle02Icon,
  ComputerIcon,
  FileEditIcon,
  ArchiveIcon,
  Cancel01Icon,
  DragDropVerticalIcon,
  GitCommitHorizontalIcon,
  GitMergeIcon,
  GitPullRequestClosedIcon,
  GitPullRequestDraftIcon,
  GitPullRequestIcon,
  LaptopIcon,
  Layers01Icon,
  LinkSquare02Icon,
  Note01Icon,
  Telescope02Icon,
  Brain03Icon,
  InternetIcon,
  McpServerIcon,
  SparklesIcon,
  MoreHorizontalIcon,
  PlusMinusSquare01Icon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { MessageCircleIcon } from "@/lib/hugeicons-derived";
import { LoadedModelMark } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { BookIcon, GitBranchIcon } from "lucide-react";
import { Reorder, useDragControls } from "motion/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import {
  Fragment,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
  type RefObject,
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { create } from "zustand";
import { compareModelDisplayName } from "../lib/external-model-label";
import {
  type SummarySectionId,
  type SummarySource,
  linkDomain,
  moveSection,
  threadSources,
} from "../lib/chat-summary";
import { setSummaryOrder, useSummaryOrder } from "../stores/summary-order-store";
import { useChatProjects } from "../hooks/use-chat-projects";
import { useChatActive } from "../runtime-provider";
import { taskProgress } from "../lib/task-list";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useChatEdits } from "../stores/chat-edits-store";
import { usePullRequests, useUncommittedCounts } from "../hooks/use-branch-changes";
import { useStudioDevice } from "../hooks/use-studio-device";
import type { GitState, PullRequest } from "../api/project-git-api";
import { canCreatePull, githubRepository, pullRequestUrl } from "../lib/git-actions";
import { PULL_KINDS, dismissPull, setPullKind, usePullStore } from "../stores/pull-request-store";
import { PULL_KIND_LABEL } from "./create-pull-dialog";
import { terminalResearchStatuses, useResearchRunStore } from "../stores/research-run-store";
import { useInstructionsRequest } from "../stores/run-settings-dock";
import { type RunningTask, useBackgroundWork } from "./activity";
import {
  openProjectFolderFiles,
  useFilesProjectId,
  useFilesProjectTurns,
} from "./chat-files-menu";
import { type ChangesScope, openChanges, useGitState, useReplyElsewhere, useReplyRunning } from "./git-common";
import { Counts, MenuIcon, MoreMenu, RowAction } from "./edits";
import { StopTask, TaskTime } from "./task-controls";
import { useTaskList } from "./task-list";
import { openAppsPage } from "@/features/connectors";
import { useEnabledMcpServersStore } from "../stores/enabled-mcp-servers-store";

const useSummaryStore = create<{ sources: SummarySource[]; hasMessages: boolean }>(() => ({
  sources: [],
  hasMessages: false,
}));

export function chatHasMessages(): boolean {
  return useSummaryStore.getState().hasMessages;
}

export function useChatHasMessages(): boolean {
  return useSummaryStore((state) => state.hasMessages);
}

export function SummaryBridge() {
  const settled = useAuiState(({ thread }) => (thread.isRunning ? null : thread.messages));
  const hasMessages = useAuiState(({ thread }) => thread.messages.length > 0);
  const shown = useChatActive();
  const threadId = useAuiState(({ threadListItem }) => threadListItem.id);
  const sourcesOf = useRef<string | null>(null);
  useEffect(() => {
    if (!shown) {
      sourcesOf.current = null;
      useSummaryStore.setState({ sources: [], hasMessages: false });
    } else if (settled) {
      sourcesOf.current = threadId;
      useSummaryStore.setState({ sources: threadSources(settled) });
    } else if (sourcesOf.current !== threadId) {
      sourcesOf.current = threadId;
      useSummaryStore.setState({ sources: [] });
    }
  }, [settled, shown, threadId]);
  useEffect(() => {
    if (shown) useSummaryStore.setState({ hasMessages });
  }, [hasMessages, shown]);
  useEffect(() => () => useSummaryStore.setState({ sources: [], hasMessages: false }), []);
  return null;
}

export const SUMMARY_PREVIEW_ROWS = 5;

export const SUMMARY_ROW =
  "sidebar-nav-btn flex h-[calc(30px*var(--ui-space-scale,1))] w-full min-w-0 cursor-pointer items-center gap-[calc(8.5px*var(--ui-space-scale,1))] rounded-full pl-3 pr-3 text-start text-ui-14p5 leading-ui-19 tracking-nav font-medium focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";
export const SUMMARY_ICON = "size-icon shrink-0";
// For a row that holds more than one button.
const ROW_TARGET =
  "flex h-full min-w-0 flex-1 cursor-pointer items-center gap-[calc(8.5px*var(--ui-space-scale,1))] rounded-full pl-3 text-start focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";
const META = "max-w-[45%] shrink-0 truncate text-ui-13 font-normal tabular-nums text-nav-fg-muted";
const SECTION_STATE_KEY = "unsloth_chat_summary_sections";

function loadCollapsed(): Record<string, boolean> {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(SECTION_STATE_KEY) ?? "{}");
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function AddButton({
  label,
  onClick,
  asTrigger = false,
}: {
  label: string;
  onClick?: () => void;
  asTrigger?: boolean;
}) {
  const button = (
    <button type="button" aria-label={label} onClick={onClick} className="sidebar-header-action">
      <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
    </button>
  );
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        {asTrigger ? <DropdownMenuTrigger asChild={true}>{button}</DropdownMenuTrigger> : button}
      </TooltipPrimitive.Trigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

function SectionHandle({ id, label, onPointerDown }: { id: SummarySectionId; label: string; onPointerDown: (event: PointerEvent) => void }) {
  const t = useT();
  const hint = t("promptQueue.dragTooltip");
  const move = (event: KeyboardEvent<HTMLButtonElement>) => {
    const handle = event.currentTarget;
    const sections = handle.closest("[data-chat-summary]")?.querySelectorAll<HTMLElement>("[data-summary-section]") ?? [];
    const { order } = useSummaryOrder.getState();
    const shown = [...sections].map((section) => section.dataset.summarySection ?? "");
    const next = moveSection(order, shown, id, event.key);
    if (next === order) return;
    event.preventDefault();
    setSummaryOrder(next);
    // Moving the section in the page drops its focus.
    window.requestAnimationFrame(() => handle.focus());
  };
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          data-section-handle=""
          aria-label={`${hint}: ${label}`}
          aria-description={t("promptQueue.reorderInstructions")}
          onPointerDown={onPointerDown}
          onKeyDown={move}
          className="sidebar-header-action cursor-grab touch-none focus-visible:ring-1 focus-visible:ring-ring active:cursor-grabbing"
        >
          <HugeiconsIcon icon={DragDropVerticalIcon} strokeWidth={1.75} className="size-icon" />
        </button>
      </TooltipPrimitive.Trigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {hint}
      </TooltipContent>
    </Tooltip>
  );
}

const SectionBounds = createContext<RefObject<HTMLElement | null> | null>(null);

function SummarySection({
  id,
  label,
  add,
  children,
}: {
  id: SummarySectionId;
  label: string;
  add?: ReactNode;
  children?: ReactNode;
}) {
  const t = useT();
  const controls = useDragControls();
  const bounds = useContext(SectionBounds);
  // Until it has landed: the drag's own layer ends on release, with the card still over its neighbour.
  const [lifted, setLifted] = useState(false);
  const [collapsed, setCollapsed] = useState(() => loadCollapsed()[id] === true);
  const toggle = () => {
    const next = !collapsed;
    setCollapsed(next);
    try {
      window.localStorage.setItem(SECTION_STATE_KEY, JSON.stringify({ ...loadCollapsed(), [id]: next }));
    } catch {
    }
  };
  return (
    <Reorder.Item
      as="section"
      value={id}
      dragListener={false}
      dragControls={controls}
      dragConstraints={bounds ?? undefined}
      dragElastic={0}
      layout="position"
      onDragStart={() => setLifted(true)}
      onDragTransitionEnd={() => setLifted(false)}
      data-summary-section={id}
      // The divider takes no room, so a section keeps its height wherever it is dropped.
      className={cn(
        "relative rounded-2xl py-[calc(12px*var(--ui-space-scale,1))] [&+&]:before:absolute [&+&]:before:inset-x-3 [&+&]:before:top-0 [&+&]:before:border-t [&+&]:before:border-[rgb(0_0_0_/_calc(0.08*var(--contrast-wash-gain,1)))] dark:[&+&]:before:border-[rgb(255_255_255_/_calc(0.08*var(--contrast-wash-gain,1)))]",
        lifted && "z-10! bg-popover shadow-lg before:hidden",
      )}
    >
      <div className="group/sidebar-header flex h-[calc(28px*var(--ui-space-scale,1))] items-center gap-1 pl-3 pr-[calc(9px*var(--ui-space-scale,1))] text-ui-14 leading-ui-17 font-medium text-nav-fg/75">
        <button
          type="button"
          onClick={toggle}
          aria-expanded={!collapsed}
          aria-label={t(collapsed ? "chatFiles.summary.expand" : "chatFiles.summary.collapse", { label })}
          className="group/sb-collap flex min-w-0 flex-1 cursor-pointer items-center gap-1 rounded-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        >
          <span className="min-w-0 truncate">{label}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            className={cn(
              "size-3.5 shrink-0 transition-[transform,opacity] duration-200",
              collapsed
                ? "-rotate-90 opacity-100"
                : "opacity-0 group-hover/sidebar-header:opacity-100 group-focus-visible/sb-collap:opacity-100",
            )}
          />
        </button>
        {add}
        <SectionHandle
          id={id}
          label={label}
          onPointerDown={(event) => {
            event.preventDefault();
            controls.start(event);
          }}
        />
      </div>
      {collapsed ? null : <ul className="flex flex-col">{children}</ul>}
    </Reorder.Item>
  );
}

export function SummaryRow({
  icon,
  label,
  meta,
  muted = false,
  onClick,
  data,
}: {
  icon?: ReactNode;
  label: ReactNode;
  meta?: ReactNode;
  muted?: boolean;
  onClick?: () => void;
  data?: string;
}) {
  const body = (
    <>
      {icon}
      <span dir="auto" className="min-w-0 flex-1 truncate">
        {label}
      </span>
      {meta ? <span className={META}>{meta}</span> : null}
    </>
  );
  return (
    <li>
      {onClick ? (
        <button
          type="button"
          onClick={onClick}
          data-summary-row={data}
          className={cn(SUMMARY_ROW, muted && "text-nav-fg-muted")}
        >
          {body}
        </button>
      ) : (
        <div data-summary-row={data} className={cn(SUMMARY_ROW, "cursor-default hover:!bg-transparent")}>
          {body}
        </div>
      )}
    </li>
  );
}

export const summaryGlyph = (icon: IconSvgElement) => (
  <HugeiconsIcon icon={icon} strokeWidth={1.75} className={SUMMARY_ICON} />
);

export function SummaryViewAll({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <SummaryRow
      muted={true}
      icon={summaryGlyph(MoreHorizontalIcon)}
      label={label}
      onClick={onClick}
      data="view-all"
    />
  );
}

function afterClose(close: () => void, run: () => void) {
  close();
  window.setTimeout(run, 120);
}

function SourceThumb({ source }: { source: SummarySource }) {
  const [failed, setFailed] = useState(false);
  if (source.kind === "attachment" && source.image && !failed) {
    return (
      <img
        src={source.image}
        alt=""
        draggable={false}
        onError={() => setFailed(true)}
        className={cn(SUMMARY_ICON, "rounded-[4px] object-cover")}
      />
    );
  }
  return summaryGlyph(source.kind === "link" ? InternetIcon : Attachment01Icon);
}

function SourcesSection({ onJump, onClose }: { onJump: (messageId: string) => void; onClose: () => void }) {
  const t = useT();
  const sources = useSummaryStore((state) => state.sources);
  const [expanded, setExpanded] = useState(false);
  const attach = () => afterClose(onClose, () => triggerShortcut("attachFiles"));
  const connect = () => afterClose(onClose, () => openAppsPage());
  const more = sources.length > SUMMARY_PREVIEW_ROWS;
  if (!sources.length) return null;
  return (
    <SummarySection
      id="sources"
      label={t("chatFiles.summary.sources")}
      add={
        <DropdownMenu>
          <AddButton label={t("chatFiles.summary.addSource")} asTrigger={true} />
          <DropdownMenuContent
            align="end"
            sideOffset={4}
            className="unsloth-plus-menu sidebar-row-menu sidebar-menu w-52"
          >
            <DropdownMenuItem onSelect={attach}>
              <HugeiconsIcon icon={Attachment01Icon} strokeWidth={1.75} />
              {t("chatFiles.summary.attachFiles")}
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={connect}>
              <HugeiconsIcon icon={McpServerIcon} strokeWidth={1.75} />
              {t("chatFiles.summary.connectApps")}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      }
    >
      {(expanded ? sources : sources.slice(0, SUMMARY_PREVIEW_ROWS)).map((source) => (
        <SummaryRow
          key={source.id}
          data={source.id}
          icon={<SourceThumb source={source} />}
          label={source.kind === "link" ? source.title || linkDomain(source.url) : source.name}
          meta={source.kind === "link" && source.title ? linkDomain(source.url) : undefined}
          onClick={() =>
            source.kind === "link" ? openLink(source.url) : onJump(source.messageId)
          }
        />
      ))}
      {more ? (
        <SummaryViewAll
          label={
            expanded
              ? t("chatFiles.summary.showLess")
              : t("chatFiles.summary.viewAll", { count: sources.length })
          }
          onClick={() => setExpanded((value) => !value)}
        />
      ) : null}
    </SummarySection>
  );
}

function MemoryRow() {
  const t = useT();
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const projectId = useChatRuntimeStore((state) => state.activeProjectId);
  const [memory, setMemory] = useState<LearnedMemory | null>(null);
  const query = threadId
    ? new URLSearchParams({ thread_id: threadId }).toString()
    : projectId
      ? new URLSearchParams({ project_id: projectId }).toString()
      : "";
  useEffect(() => {
    if (incognito) return;
    let cancelled = false;
    void requestLearnedMemory(query)
      .then((result) => {
        if (!cancelled) setMemory(result);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [query, incognito]);
  const projectOff = memory?.project_mode === "off";
  const on = !incognito && !projectOff && Boolean(memory?.enabled && memory.thread_enabled);
  const disabled = incognito || !memory || projectOff;
  const toggle = () => {
    if (disabled || !memory) return;
    const patch = on
      ? { enabled: false }
      : { enabled: true, ...(memory.thread_enabled ? {} : { thread_enabled: true }) };
    void requestLearnedMemory(query, patch)
      .then((result) => {
        setMemory(result);
        void refreshContextUsage({ invalidate: true });
      })
      .catch((error: unknown) => {
        toast.error(t("chatFiles.summary.memoryFailed"), {
          description: error instanceof Error ? error.message : String(error),
        });
      });
  };
  return (
    <SummaryRow
      data="memory"
      icon={summaryGlyph(Brain03Icon)}
      label={t("chatFiles.summary.memory")}
      meta={
        <Switch
          size="sm"
          checked={on}
          disabled={disabled}
          tabIndex={-1}
          aria-hidden={true}
          className="pointer-events-none"
        />
      }
      onClick={disabled ? undefined : toggle}
    />
  );
}

function ProgressSection({ onClose }: { onClose: () => void }) {
  const t = useT();
  const plan = useTaskList();
  const research = useLatestResearch();
  if (!plan && !research) return null;
  const progress = plan ? taskProgress(plan) : null;
  return (
    <SummarySection id="activity" label={t("chatFiles.summary.activity")}>
      {progress ? (
        <SummaryRow
          data="plan"
          icon={summaryGlyph(CheckListIcon)}
          label={t("browser.surfaces.plan")}
          meta={t("browser.surfaces.tasksProgress", { done: progress.done, total: progress.total })}
          onClick={() => afterClose(onClose, openBackgroundTasks)}
        />
      ) : null}
      {research ? (
        <SummaryRow
          data="research"
          icon={summaryGlyph(Telescope02Icon)}
          label={research.title ?? t("browser.surfaces.research")}
          onClick={() =>
            afterClose(onClose, () =>
              useBrowserStore
                .getState()
                .openSurface({ surface: "research", runId: research.runId }),
            )
          }
        />
      ) : null}
    </SummarySection>
  );
}

const openBackgroundTasks = () =>
  useBrowserStore.getState().openSurface({ surface: "activity" });

function RunningTaskRow({ task, onClick }: { task: RunningTask; onClick: () => void }) {
  const { item, text, icon } = task;
  return (
    <li
      data-summary-row={item.id}
      className={cn(SUMMARY_ROW, "pr-[calc(5px*var(--ui-space-scale,1))] pl-0")}
    >
      <button type="button" onClick={onClick} onMouseEnter={titleWhenCut(text)} className={ROW_TARGET}>
        {summaryGlyph(icon)}
        <span dir="auto" className="min-w-0 flex-1 truncate">
          {text}
        </span>
      </button>
      <TaskTime since={item.since} className="text-ui-13p5 font-normal" />
      <span className="flex size-7 shrink-0 items-center justify-center">
        {item.stop ? <StopTask item={item} name={text} /> : <Spinner className="size-3.5" />}
      </span>
    </li>
  );
}

function BackgroundTasksSection({ onClose }: { onClose: () => void }) {
  const t = useT();
  const { running, finished, failed } = useBackgroundWork();
  if (!running.length && !finished) return null;
  const open = () => afterClose(onClose, openBackgroundTasks);
  const shown = running.slice(0, SUMMARY_PREVIEW_ROWS);
  return (
    <SummarySection id="tasks" label={t("browser.surfaces.activity")}>
      {shown.map((task) => (
        <RunningTaskRow key={task.item.id} task={task} onClick={open} />
      ))}
      {running.length > shown.length ? (
        <SummaryViewAll
          label={t("chatFiles.summary.viewAll", { count: running.length })}
          onClick={open}
        />
      ) : null}
      {finished > 0 ? (
        <SummaryRow
          data="finished"
          icon={summaryGlyph(Layers01Icon)}
          label={
            <>
              {t("browser.surfaces.activityFinished", { count: finished })}
              {failed ? (
                <span className="text-destructive">
                  {" · "}
                  {t("browser.surfaces.activityFailed", { count: failed })}
                </span>
              ) : null}
            </>
          }
          onClick={open}
        />
      ) : null}
    </SummarySection>
  );
}

/** Once it has ended: a running one is a background task. */
function useLatestResearch(): { runId: string; title?: string } | null {
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const runId = useResearchRunStore((state) =>
    threadId ? state.latestRunByThreadId[threadId] : undefined,
  );
  const title = useResearchRunStore((state) =>
    runId ? state.sessions[runId]?.run.plan?.title : undefined,
  );
  const ended = useResearchRunStore((state) =>
    terminalResearchStatuses.has(runId ? (state.sessions[runId]?.run.status ?? "") : ""),
  );
  return runId && ended ? { runId, title } : null;
}

type ProjectGit = {
  projectId: string | null;
  refresh: string;
  name?: string;
  branch?: string;
  state: GitState | null;
};

// Activity makes way for Run settings and back, and should not come back empty.
const lastGit = new Map<string, GitState>();

function useProjectGit(): ProjectGit {
  const projectId = useFilesProjectId();
  const refresh = String(useFilesProjectTurns());
  const { projects } = useChatProjects();
  const project = projects.find(({ id }) => id === projectId);
  const known = project?.workingFolderBranch;
  const { state: read } = useGitState(known ? projectId : null, refresh);
  useEffect(() => {
    if (projectId && read) lastGit.set(projectId, read);
  }, [projectId, read]);
  const state = read ?? (known && projectId ? (lastGit.get(projectId) ?? null) : null);
  return { projectId, refresh, name: project?.name, branch: state?.branch ?? known ?? undefined, state };
}

const PULL_LOOK: Record<PullRequest["state"], [IconSvgElement, string, TranslationKey]> = {
  open: [GitPullRequestIcon, "text-emerald-600 dark:text-emerald-400", "chatExtras.git.pullOpen"],
  draft: [GitPullRequestDraftIcon, "text-nav-fg-muted", "chatExtras.git.pullDraft"],
  merged: [GitMergeIcon, "text-violet-600 dark:text-violet-400", "chatExtras.git.pullMerged"],
  closed: [GitPullRequestClosedIcon, "text-red-600 dark:text-red-400", "chatExtras.git.pullClosed"],
};
const CHECKS_DOT = {
  passed: "bg-emerald-600 dark:bg-emerald-400",
  pending: "bg-nav-fg-muted",
  failed: "bg-red-600 dark:bg-red-400",
};

const PULL_GROUP =
  "flex h-[calc(24px*var(--ui-space-scale,1))] shrink-0 items-stretch overflow-hidden rounded-[calc(8px*var(--ui-space-scale,1))] bg-[color-mix(in_oklab,var(--foreground)_calc(9%*var(--contrast-wash-gain,1)),transparent)] text-ui-13 font-medium text-nav-fg";
const PULL_BUTTON =
  "cursor-pointer transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring data-open:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)]";

function CreatePullButton({ git, onClose }: { git: ProjectGit; onClose: () => void }) {
  const t = useT();
  const { projectId, state } = git;
  const kind = usePullStore((store) => store.kind);
  const elsewhere = useReplyElsewhere(state?.replying);
  const replying = useReplyRunning() || elsewhere;
  const waiting = replying || Boolean(state?.inUse);
  const start = () => {
    const page = state && kind === "manual" && !state.changed ? pullRequestUrl(state) : null;
    if (page) openExternalLink(page);
    else afterClose(onClose, () => usePullStore.setState({ writing: projectId }));
  };
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <span data-create-pull-button={kind} className={cn(PULL_GROUP, waiting && "opacity-50")}>
          <button
            type="button"
            aria-disabled={waiting}
            onClick={() => !waiting && start()}
            className={cn(PULL_BUTTON, "px-2", waiting && "cursor-default")}
          >
            {t(PULL_KIND_LABEL[kind])}
          </button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <button
                type="button"
                aria-label={t("browser.more")}
                className={cn(PULL_BUTTON, "border-s border-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] px-1")}
              >
                <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.75} className="size-3.5" />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" sideOffset={4} className="browser-menu library-actions-menu w-56">
              {PULL_KINDS.map((option) => (
                <Fragment key={option}>
                  {option === "manual" ? <DropdownMenuSeparator className="mx-3" /> : null}
                  <DropdownMenuItem role="menuitemradio" aria-checked={option === kind} onSelect={() => setPullKind(option)}>
                    <span className="flex-1">{t(PULL_KIND_LABEL[option])}</span>
                    {option === kind ? <HugeiconsIcon icon={MenuTickIcon} strokeWidth={1.75} className="size-icon" /> : null}
                  </DropdownMenuItem>
                </Fragment>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        </span>
      </TooltipPrimitive.Trigger>
      {waiting ? (
        <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
          {t(replying ? "chatExtras.git.waitForReply" : "chatExtras.git.errors.toolsBusy")}
        </TooltipContent>
      ) : null}
    </Tooltip>
  );
}

function PullRequestRow({ pull, branch, onShow }: { pull: PullRequest; branch?: string; onShow: (scope: ChangesScope) => void }) {
  const t = useT();
  const { checks } = pull;
  const ended = pull.state === "merged" || pull.state === "closed";
  const [icon, color, label] = PULL_LOOK[pull.state];
  const checksLabel = checks && t("chatExtras.git.checksPassed", { passed: checks.passed, total: checks.total });
  const commentsLabel = t("chatExtras.git.pullComments", { count: pull.comments });
  return (
    <li
      data-summary-row={`pull:${pull.number}`}
      className="sidebar-nav-btn relative rounded-[calc(10px*var(--ui-space-scale,1))] text-ui-14p5 leading-ui-19 tracking-nav font-medium"
    >
      <button
        type="button"
        onClick={() => openExternalLink(pull.url)}
        className={cn(ROW_TARGET, "h-auto w-full items-start rounded-[inherit] py-[calc(6px*var(--ui-space-scale,1))] pr-3")}
      >
        <span title={t(label)} className={cn("shrink-0", color)}>
          {summaryGlyph(icon)}
          <span className="sr-only">{t(label)}</span>
        </span>
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className={cn("flex", ended ? "pe-14" : "pe-7")}>
            <span dir="auto" onMouseEnter={titleWhenCut(pull.title)} className="truncate">
              {pull.title}
            </span>
          </span>
          <span className="flex items-center gap-2 text-ui-13p5 font-normal tabular-nums text-nav-fg-muted">
            <span>#{pull.number}</span>
            <Counts added={pull.added} removed={pull.removed} zeros={true} className="text-ui-13p5" />
            <span className="ms-auto flex items-center gap-2.5">
              {pull.comments ? (
                <span title={commentsLabel} className="flex items-center gap-1">
                  <HugeiconsIcon icon={MessageCircleIcon} strokeWidth={1.75} aria-hidden="true" className="size-3.5" />
                  <span aria-hidden="true">{pull.comments}</span>
                  <span className="sr-only">{commentsLabel}</span>
                </span>
              ) : null}
              {checks && !ended ? (
                <span title={checksLabel ?? undefined} data-checks={checks.state} className="flex items-center gap-1.5">
                  <span className={cn("size-2 rounded-full", CHECKS_DOT[checks.state])} />
                  {checks.state === "passed" ? null : (
                    <span aria-hidden="true">
                      {checks.passed}/{checks.total}
                    </span>
                  )}
                  <span className="sr-only">{checksLabel}</span>
                </span>
              ) : null}
            </span>
          </span>
        </span>
      </button>
      <span className="absolute end-[calc(5px*var(--ui-space-scale,1))] top-[calc(6px*var(--ui-space-scale,1))] flex h-[1lh] items-center">
        {ended ? (
          <RowAction icon={ArchiveIcon} label={t("settings.keyboardShortcuts.actions.archiveChat.label")} onClick={() => triggerShortcut("archiveChat")} />
        ) : null}
        <MoreMenu className="text-nav-fg">
          <DropdownMenuItem onSelect={() => openExternalLink(pull.url)}>
            <MenuIcon icon={LinkSquare02Icon} />
            {t("chatExtras.git.openOnGitHub")}
          </DropdownMenuItem>
          {checks ? (
            <DropdownMenuItem onSelect={() => openExternalLink(`${pull.url}/checks`)}>
              <MenuIcon icon={CheckmarkCircle02Icon} />
              {t("chatExtras.git.viewChecks")}
            </DropdownMenuItem>
          ) : null}
          <DropdownMenuSeparator className="mx-3" />
          <DropdownMenuItem onSelect={() => onShow("branch")}>
            <MenuIcon icon={PlusMinusSquare01Icon} />
            {t("chatExtras.edits.branch")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => onShow("history")}>
            <MenuIcon icon={GitCommitHorizontalIcon} />
            {t("chatExtras.git.history")}
          </DropdownMenuItem>
          <DropdownMenuSeparator className="mx-3" />
          <DropdownMenuItem onSelect={() => void copyToClipboard(pull.url)}>
            <MenuIcon icon={Copy01Icon} />
            {t("browser.copyLink")}
          </DropdownMenuItem>
          {branch ? (
            <DropdownMenuItem onSelect={() => void copyToClipboard(branch)}>
              <GitBranchIcon aria-hidden="true" strokeWidth={1.75} className="size-icon" />
              {t("chatExtras.git.copyBranch")}
            </DropdownMenuItem>
          ) : null}
          <DropdownMenuSeparator className="mx-3" />
          <DropdownMenuItem onSelect={() => dismissPull(pull.url)}>
            <MenuIcon icon={Cancel01Icon} />
            {t("chatExtras.git.dismissPull")}
          </DropdownMenuItem>
        </MoreMenu>
      </span>
    </li>
  );
}

function ChangesSection({ git, onClose }: { git: ProjectGit; onClose: () => void }) {
  const t = useT();
  const { projectId, refresh, state } = git;
  const edits = useChatEdits();
  const pulls = usePullRequests(projectId, state, refresh);
  const counts = useUncommittedCounts(projectId, state, refresh);
  const dismissed = usePullStore((store) => store.dismissed);
  const listed = pulls?.filter(({ url }) => !dismissed.includes(url));
  const creates = Boolean(state && pulls !== undefined && canCreatePull(state, pulls));
  const last = pulls === undefined || pulls?.length ? null : state?.last;
  const show = (scope: ChangesScope) => () =>
    afterClose(onClose, () => openChanges(scope));
  const edited = {
    added: edits.reduce((sum, file) => sum + file.added, 0),
    removed: edits.reduce((sum, file) => sum + file.removed, 0),
  };
  const uncommittedToo = counts?.added === edited.added && counts.removed === edited.removed;
  if (!listed?.length && !state?.changed && !edits.length && !last && !creates) return null;
  const uncommitted = state?.changed ? (counts ? <Counts {...counts} zeros={true} className="text-ui-13p5" /> : state.changed) : null;
  return (
    <SummarySection id="changes" label={t("browser.file.changes")}>
      {creates ? (
        <li data-summary-row="create-pull" className={cn(SUMMARY_ROW, "pl-0")}>
          <button
            type="button"
            title={t(state?.changed ? "chatExtras.edits.uncommitted" : "chatExtras.git.history")}
            onClick={show(state?.changed ? "uncommitted" : "history")}
            className={ROW_TARGET}
          >
            {summaryGlyph(state?.changed ? PlusMinusSquare01Icon : GitCommitHorizontalIcon)}
            <span dir="auto" className="min-w-0 truncate">
              {state?.changed ? git.name : state?.last?.subject}
            </span>
            {uncommitted ? <span className="shrink-0 text-ui-13p5 font-normal text-nav-fg-muted">{uncommitted}</span> : null}
          </button>
          <CreatePullButton git={git} onClose={onClose} />
        </li>
      ) : null}
      {listed?.map((pull) => (
        <PullRequestRow key={pull.url} pull={pull} branch={git.branch} onShow={(scope) => show(scope)()} />
      ))}
      {state?.changed && !creates ? (
        <SummaryRow
          data="uncommitted"
          icon={summaryGlyph(PlusMinusSquare01Icon)}
          label={t("chatExtras.edits.uncommitted")}
          meta={uncommitted}
          onClick={show("uncommitted")}
        />
      ) : null}
      {edits.length > 0 && !uncommittedToo ? (
        <SummaryRow
          data="edits"
          icon={summaryGlyph(FileEditIcon)}
          label={t("chatExtras.edits.allEdits")}
          meta={<Counts {...edited} zeros={true} className="text-ui-13p5" />}
          onClick={() =>
            afterClose(onClose, () =>
              useBrowserStore.getState().openSurface({ surface: "edits" }),
            )
          }
        />
      ) : null}
      {last && (state?.changed || !creates) ? (
        <SummaryRow
          data="last-commit"
          icon={summaryGlyph(GitCommitHorizontalIcon)}
          label={last.subject}
          onClick={show("history")}
        />
      ) : null}
    </SummarySection>
  );
}

function GitRows({ git, onClose }: { git: ProjectGit; onClose: () => void }) {
  const t = useT();
  const { branch, state } = git;
  if (!branch) return null;
  const meta = [
    state?.worktree ? t("chatFiles.summary.worktree") : null,
    state?.ahead ? `↑${state.ahead}` : null,
    state?.incoming || state?.behind ? `↓${state.incoming || state.behind}` : null,
  ];
  const repository = state && githubRepository(state);
  return (
    <>
      <SummaryRow
        data="branch"
        icon={<GitBranchIcon aria-hidden="true" strokeWidth={1.75} className={SUMMARY_ICON} />}
        label={branch}
        meta={meta.filter(Boolean).join(" ")}
        onClick={() => afterClose(onClose, () => openChanges("uncommitted"))}
      />
      {repository ? (
        <SummaryRow
          data="repository"
          icon={<BookIcon aria-hidden="true" strokeWidth={1.75} className={SUMMARY_ICON} />}
          label={repository}
          onClick={() => openExternalLink(`https://github.com/${repository}`)}
        />
      ) : null}
    </>
  );
}

function EnvironmentSection({ git, onClose }: { git: ProjectGit; onClose: () => void }) {
  const pickModel = () => afterClose(onClose, () => triggerShortcut("openModelPicker"));
  const t = useT();
  const checkpoint = useChatRuntimeStore((state) => state.params.checkpoint);
  const variant = useChatRuntimeStore((state) => state.activeGgufVariant);
  const projectId = useChatRuntimeStore((state) => state.activeProjectId);
  const { projects } = useChatProjects();
  const project = projectId ? projects.find((entry) => entry.id === projectId) : undefined;
  const folder = (project?.workingFolderDisplay ?? project?.workingFolder)
    ?.split(/[\\/]/)
    .filter(Boolean)
    .pop();
  const device = useStudioDevice();
  const instructed = useChatRuntimeStore((state) => Boolean(state.params.systemPrompt?.trim()));
  const editInstructions = () =>
    afterClose(onClose, () => useInstructionsRequest.setState({ asked: true }));
  return (
    <SummarySection id="environment" label={t("chatFiles.summary.environment")}>
      <SummaryRow
        icon={
          checkpoint ? (
            <span className="grid size-icon shrink-0 place-items-center">
              <LoadedModelMark
                modelId={checkpoint}
                label={compareModelDisplayName(checkpoint)}
                fallback={summaryGlyph(SparklesIcon)}
              />
            </span>
          ) : (
            summaryGlyph(SparklesIcon)
          )
        }
        label={checkpoint ? compareModelDisplayName(checkpoint) : t("chatFiles.summary.noModel")}
        meta={checkpoint ? variant : null}
        onClick={pickModel}
      />
      {device?.name ? (
        <SummaryRow
          data="device"
          icon={summaryGlyph(device.platform === "mac" ? LaptopIcon : ComputerIcon)}
          label={device.name}
        />
      ) : null}
      {project ? (
        <SummaryRow
          data="project"
          icon={summaryGlyph(ProjectIcon)}
          label={project.name}
          meta={folder === project.name ? undefined : folder}
          onClick={() => afterClose(onClose, openProjectFolderFiles)}
        />
      ) : null}
      <GitRows git={git} onClose={onClose} />
      <SummaryRow
        data="instructions"
        icon={summaryGlyph(Note01Icon)}
        label={t("chatFiles.summary.instructions")}
        meta={t(instructed ? "chatFiles.summary.on" : "chatFiles.summary.add")}
        onClick={editInstructions}
      />
      <MemoryRow />
    </SummarySection>
  );
}

function ConnectorsSection({ onClose }: { onClose: () => void }) {
  const t = useT();
  const names = useEnabledMcpServersStore((state) => state.names);
  const open = () => afterClose(onClose, () => openAppsPage());
  if (!names.length) return null;
  return (
    <SummarySection
      id="connectors"
      label={t("chatFiles.summary.connectors")}
      add={<AddButton label={t("chatFiles.summary.connectApps")} onClick={open} />}
    >
      {names.map((name) => (
        <SummaryRow key={name} icon={summaryGlyph(McpServerIcon)} label={name} onClick={open} />
      ))}
    </SummarySection>
  );
}

export function ChatSummaryPage({
  outputs,
  onJump,
  onClose,
}: {
  outputs: ReactNode;
  onJump: (messageId: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const git = useProjectGit();
  const order = useSummaryOrder((state) => state.order);
  const group = useRef<HTMLDivElement>(null);
  const create = () => afterClose(onClose, () => triggerShortcut("openComposerMenu"));
  const sections: Record<SummarySectionId, ReactNode> = {
    environment: <EnvironmentSection git={git} onClose={onClose} />,
    changes: <ChangesSection git={git} onClose={onClose} />,
    activity: <ProgressSection onClose={onClose} />,
    tasks: <BackgroundTasksSection onClose={onClose} />,
    outputs: outputs ? (
      <SummarySection
        id="outputs"
        label={t("chatFiles.summary.outputs")}
        add={<AddButton label={t("chatFiles.summary.createOutput")} onClick={create} />}
      >
        {outputs}
      </SummarySection>
    ) : null,
    sources: <SourcesSection onJump={onJump} onClose={onClose} />,
    connectors: <ConnectorsSection onClose={onClose} />,
  };
  return (
    <SectionBounds.Provider value={group}>
      <Reorder.Group
        ref={group}
        as="div"
        axis="y"
        values={order}
        onReorder={setSummaryOrder}
        data-chat-summary=""
        className="my-[calc(-12px*var(--ui-space-scale,1))]"
      >
        {order.map((id) => (
          <Fragment key={id}>{sections[id]}</Fragment>
        ))}
      </Reorder.Group>
    </SectionBounds.Provider>
  );
}
