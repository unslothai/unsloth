// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useBrowserStore } from "@/features/browser";
import { triggerShortcut } from "@/features/settings";
import { type LearnedMemory, requestLearnedMemory } from "@/features/settings/api/learned-memory";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { ProjectIcon } from "@/lib/project-icon";
import { toast } from "@/lib/toast";
import { useT } from "@/i18n";
import { openExternalLink, openLink } from "@/lib/open-link";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  Attachment01Icon,
  CheckListIcon,
  ComputerIcon,
  ComputerTerminal01Icon,
  GitCommitHorizontalIcon,
  GitPullRequestIcon,
  LaptopIcon,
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
import { WrenchIcon } from "@/lib/wrench-icon";
import { LoadedModelMark } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { GitBranchIcon } from "lucide-react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { create } from "zustand";
import { useShallow } from "zustand/react/shallow";
import { compareModelDisplayName } from "../lib/external-model-label";
import { type SummarySource, linkDomain, threadSources } from "../lib/chat-summary";
import { useChatProjects } from "../hooks/use-chat-projects";
import { useChatActive } from "../runtime-provider";
import { taskProgress } from "../lib/task-list";
import { codeToolsOn, useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useChatEdits } from "../stores/chat-edits-store";
import { useStudioDevice } from "../hooks/use-studio-device";
import { pullRequestUrl, syncStep } from "../lib/git-actions";
import { useResearchRunStore } from "../stores/research-run-store";
import { useInstructionsRequest } from "../stores/run-settings-dock";
import { useFinishedSteps, useRunningActivityLine } from "./activity";
import {
  openProjectFolderFiles,
  useFilesProjectId,
  useFilesProjectTurns,
} from "./chat-files-menu";
import { openChanges, useGitState } from "./git-common";
import { Counts } from "./edits";
import { useTaskList } from "./task-list";
import { openAppsPage } from "@/features/connectors";
import { useEnabledMcpServersStore } from "../stores/enabled-mcp-servers-store";

const useSummaryStore = create<{
  sources: SummarySource[];
  hasMessages: boolean;
  shownId: string | null;
  unsentId: string | null;
}>(() => ({
  sources: [],
  hasMessages: false,
  shownId: null,
  unsentId: null,
}));

export function chatHasMessages(): boolean {
  return useSummaryStore.getState().hasMessages;
}

/** The saved chat on screen. */
export function shownChatId(): string | null {
  return useSummaryStore.getState().shownId;
}

/** The chat on screen when it was saved before its first message, as adding documents does. */
export function savedUnsentChatId(): string | null {
  return useSummaryStore.getState().unsentId;
}

export function useChatHasMessages(): boolean {
  return useSummaryStore((state) => state.hasMessages);
}

export function SummaryBridge() {
  const settled = useAuiState(({ thread }) => (thread.isRunning ? null : thread.messages));
  const hasMessages = useAuiState(({ thread }) => thread.messages.length > 0);
  const shownId = useAuiState(({ threadListItem }) => threadListItem.remoteId ?? null);
  const unsentId = useAuiState(({ thread, threadListItem }) =>
    thread.isEmpty && !thread.isLoading ? (threadListItem.remoteId ?? null) : null,
  );
  const shown = useChatActive();
  const threadId = useAuiState(({ threadListItem }) => threadListItem.id);
  const sourcesOf = useRef<string | null>(null);
  useEffect(() => {
    if (!shown) {
      sourcesOf.current = null;
      useSummaryStore.setState({ sources: [], hasMessages: false, shownId: null, unsentId: null });
    } else if (settled) {
      sourcesOf.current = threadId;
      useSummaryStore.setState({ sources: threadSources(settled) });
    } else if (sourcesOf.current !== threadId) {
      sourcesOf.current = threadId;
      useSummaryStore.setState({ sources: [] });
    }
  }, [settled, shown, threadId]);
  useEffect(() => {
    if (shown) useSummaryStore.setState({ hasMessages, shownId, unsentId });
  }, [hasMessages, shownId, unsentId, shown]);
  useEffect(
    () => () =>
      useSummaryStore.setState({ sources: [], hasMessages: false, shownId: null, unsentId: null }),
    [],
  );
  return null;
}

export const SUMMARY_PREVIEW_ROWS = 5;

export const SUMMARY_ROW =
  "sidebar-nav-btn flex h-[calc(30px*var(--ui-space-scale,1))] w-full min-w-0 cursor-pointer items-center gap-[calc(8.5px*var(--ui-space-scale,1))] rounded-full pl-3 pr-3 text-start text-ui-14p5 leading-ui-19 tracking-nav font-medium focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";
export const SUMMARY_ICON = "size-icon shrink-0";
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

export function SummarySection({
  id,
  label,
  add,
  empty,
  children,
}: {
  id: string;
  label: string;
  add?: ReactNode;
  empty?: string | null;
  children?: ReactNode;
}) {
  const t = useT();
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
    <section
      data-summary-section={id}
      className="[&+&]:mt-[calc(10px*var(--ui-space-scale,1))] [&+&]:border-t [&+&]:border-[rgb(0_0_0_/_calc(0.08*var(--contrast-wash-gain,1)))] [&+&]:pt-[calc(10px*var(--ui-space-scale,1))] dark:[&+&]:border-[rgb(255_255_255_/_calc(0.08*var(--contrast-wash-gain,1)))]"
    >
      <div className="group/sidebar-header flex h-[calc(28px*var(--ui-space-scale,1))] items-center gap-1 pl-3 pr-[calc(5px*var(--ui-space-scale,1))] text-ui-14 leading-ui-17 font-medium text-[#80868b] dark:text-[#9aa0a6]">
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
      </div>
      {collapsed ? null : empty ? (
        <p className="flex h-[calc(30px*var(--ui-space-scale,1))] items-center pl-3 pr-4 text-ui-13 leading-ui-18 tracking-nav text-nav-fg-muted">
          {empty}
        </p>
      ) : (
        <ul className="flex flex-col">{children}</ul>
      )}
    </section>
  );
}

export function SummaryRow({
  icon,
  label,
  meta,
  muted = false,
  wide = false,
  onClick,
  data,
}: {
  icon?: ReactNode;
  label: ReactNode;
  meta?: ReactNode;
  muted?: boolean;
  wide?: boolean;
  onClick?: () => void;
  data?: string;
}) {
  const body = (
    <>
      {icon}
      <span dir="auto" className="min-w-0 flex-1 truncate">
        {label}
      </span>
      {meta ? <span className={cn(META, wide && "max-w-[75%]")}>{meta}</span> : null}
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
  return (
    <SummarySection
      id="sources"
      label={t("chatFiles.summary.sources")}
      empty={sources.length === 0 ? t("chatFiles.summary.noSources") : null}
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

function ActivitySection({ onClose }: { onClose: () => void }) {
  const t = useT();
  const plan = useTaskList();
  const running = useRunningActivityLine();
  const edits = useChatEdits();
  const { finished, failed } = useFinishedSteps();
  const research = useLatestResearch();
  if (!plan && !running && !research && !finished && edits.length === 0)
    return null;
  const progress = plan ? taskProgress(plan) : null;
  const open = () => afterClose(onClose, () => useBrowserStore.getState().openSurface({ surface: "activity" }));
  return (
    <SummarySection id="activity" label={t("chatFiles.summary.activity")}>
      {progress ? (
        <SummaryRow
          data="plan"
          icon={summaryGlyph(CheckListIcon)}
          label={t("browser.surfaces.plan")}
          meta={t("browser.surfaces.tasksProgress", { done: progress.done, total: progress.total })}
          onClick={open}
        />
      ) : null}
      {running ? (
        <SummaryRow
          data="running"
          icon={summaryGlyph(ComputerTerminal01Icon)}
          label={t("browser.surfaces.activityRunning")}
          meta={running}
          onClick={open}
        />
      ) : null}
      {finished > 0 ? (
        <SummaryRow
          data="finished"
          wide={true}
          icon={summaryGlyph(ComputerTerminal01Icon)}
          label={t("browser.surfaces.activity")}
          meta={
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
      {edits.length > 0 ? (
        <SummaryRow
          data="edits"
          icon={summaryGlyph(PlusMinusSquare01Icon)}
          label={t("browser.file.changes")}
          meta={
            <Counts
              added={edits.reduce((sum, file) => sum + file.added, 0)}
              removed={edits.reduce((sum, file) => sum + file.removed, 0)}
            />
          }
          onClick={() =>
            afterClose(onClose, () =>
              useBrowserStore.getState().openSurface({ surface: "edits" }),
            )
          }
        />
      ) : null}
    </SummarySection>
  );
}

function useLatestResearch(): { runId: string; title?: string } | null {
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const runId = useResearchRunStore((state) =>
    threadId ? state.latestRunByThreadId[threadId] : undefined,
  );
  const title = useResearchRunStore((state) =>
    runId ? state.sessions[runId]?.run.plan?.title : undefined,
  );
  return runId ? { runId, title } : null;
}

function GitSection({ onClose }: { onClose: () => void }) {
  const t = useT();
  const projectId = useFilesProjectId();
  const turns = useFilesProjectTurns();
  const { projects } = useChatProjects();
  const known = projects.find(({ id }) => id === projectId)?.workingFolderBranch;
  const { state } = useGitState(known ? projectId : null, String(turns));
  const branch = state?.branch ?? known;
  if (!branch) return null;
  const counts = [
    state?.ahead ? `↑${state.ahead}` : null,
    state?.incoming || state?.behind ? `↓${state.incoming || state.behind}` : null,
  ];
  const meta = [state?.worktree ? t("chatFiles.summary.worktree") : null, ...counts]
    .filter(Boolean)
    .join(" ");
  const pullRequest = state && !syncStep(state) ? pullRequestUrl(state) : null;
  const show = (scope: "uncommitted" | "history") => () =>
    afterClose(onClose, () => openChanges(scope));
  return (
    <SummarySection id="git" label="Git">
      <SummaryRow
        data="branch"
        icon={
          <GitBranchIcon aria-hidden="true" strokeWidth={1.75} className={SUMMARY_ICON} />
        }
        label={branch}
        meta={meta}
        onClick={show("uncommitted")}
      />
      {state?.changed ? (
        <SummaryRow
          data="uncommitted"
          icon={summaryGlyph(PlusMinusSquare01Icon)}
          label={t("chatExtras.edits.uncommitted")}
          meta={state.changed}
          onClick={show("uncommitted")}
        />
      ) : null}
      {state?.last ? (
        <SummaryRow
          data="last-commit"
          icon={summaryGlyph(GitCommitHorizontalIcon)}
          label={state.last.subject}
          onClick={show("history")}
        />
      ) : null}
      {pullRequest ? (
        <SummaryRow
          data="pull-request"
          icon={summaryGlyph(GitPullRequestIcon)}
          label={t("chatExtras.git.createPullRequest")}
          onClick={() => openExternalLink(pullRequest)}
        />
      ) : null}
    </SummarySection>
  );
}

type Tool = "search" | "code" | "mcp" | "research";

function EnvironmentSection({ onClose }: { onClose: () => void }) {
  const pickModel = () => afterClose(onClose, () => triggerShortcut("openModelPicker"));
  const pickTools = () => afterClose(onClose, () => triggerShortcut("openComposerMenu"));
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
  const tools = useChatRuntimeStore(
    useShallow((state) =>
      [
        state.toolsEnabled && "search",
        codeToolsOn(state) && "code",
        state.mcpEnabledForChat && "mcp",
        state.deepResearchEnabled && "research",
      ].filter((tool): tool is Tool => Boolean(tool)),
    ),
  );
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
      <SummaryRow
        data="instructions"
        icon={summaryGlyph(Note01Icon)}
        label={t("chatFiles.summary.instructions")}
        meta={t(instructed ? "chatFiles.summary.on" : "chatFiles.summary.add")}
        onClick={editInstructions}
      />
      <MemoryRow />
      <SummaryRow
        icon={summaryGlyph(WrenchIcon)}
        label={t("chatFiles.summary.tools")}
        meta={
          tools.length
            ? tools.map((tool) => t(`chatFiles.summary.${tool}`)).join(", ")
            : t("chatFiles.summary.toolsOff")
        }
        onClick={pickTools}
      />
    </SummarySection>
  );
}

function ConnectorsSection({ onClose }: { onClose: () => void }) {
  const t = useT();
  const names = useEnabledMcpServersStore((state) => state.names);
  const open = () => afterClose(onClose, () => openAppsPage());
  return (
    <SummarySection
      id="connectors"
      label={t("chatFiles.summary.connectors")}
      empty={names.length === 0 ? t("chatFiles.summary.noConnectors") : null}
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
  const create = () => afterClose(onClose, () => triggerShortcut("openComposerMenu"));
  return (
    <div data-chat-summary="">
      <SummarySection
        id="outputs"
        label={t("chatFiles.summary.outputs")}
        empty={outputs ? null : t("chatFiles.summary.noOutputs")}
        add={<AddButton label={t("chatFiles.summary.createOutput")} onClick={create} />}
      >
        {outputs}
      </SummarySection>
      <SourcesSection onJump={onJump} onClose={onClose} />
      <ActivitySection onClose={onClose} />
      <GitSection onClose={onClose} />
      <EnvironmentSection onClose={onClose} />
      <ConnectorsSection onClose={onClose} />
    </div>
  );
}
