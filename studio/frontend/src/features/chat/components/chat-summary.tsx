// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { triggerShortcut } from "@/features/settings";
import { type LearnedMemory, requestLearnedMemory } from "@/features/settings/api/learned-memory";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { ProjectIcon } from "@/lib/project-icon";
import { toast } from "@/lib/toast";
import { useT } from "@/i18n";
import { openLink } from "@/lib/open-link";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
// The icons Studio already uses for these: the Model hub nav row, the browser's pages, the composer's
// attach, Tools and MCP.
import {
  Attachment01Icon,
  Brain03Icon,
  DashboardCircleIcon,
  InternetIcon,
  McpServerIcon,
  MoreHorizontalIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { WrenchIcon } from "@/lib/wrench-icon";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { type ReactNode, useEffect, useState } from "react";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { create } from "zustand";
import { useShallow } from "zustand/react/shallow";
import { compareModelDisplayName } from "../lib/external-model-label";
import { type SummarySource, linkDomain, threadSources } from "../lib/chat-summary";
import { useChatProjects } from "../hooks/use-chat-projects";
import { useChatActive } from "../runtime-provider";
import { codeToolsOn, useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  useEnabledMcpServersStore,
  useMcpServersDialogStore,
} from "../stores/mcp-servers-dialog-store";

const useSummaryStore = create<{ sources: SummarySource[]; hasMessages: boolean }>(() => ({
  sources: [],
  hasMessages: false,
}));

/** A new chat has nothing to summarise, so the header shows no Summary button for it. */
export function useChatHasMessages(): boolean {
  return useSummaryStore((state) => state.hasMessages);
}

/** Publishes the shown chat's sources for the header's Summary, which renders outside the thread. */
export function SummaryBridge() {
  // Settled messages only, as the Files bridge: a streamed token must not rescan.
  const settled = useAuiState(({ thread }) => (thread.isRunning ? null : thread.messages));
  const hasMessages = useAuiState(({ thread }) => thread.messages.length > 0);
  // Compare keeps this runtime mounted behind it; only the shown chat may publish.
  const shown = useChatActive();
  useEffect(() => {
    if (!shown) useSummaryStore.setState({ sources: [], hasMessages: false });
    else if (settled) useSummaryStore.setState({ sources: threadSources(settled) });
  }, [settled, shown]);
  useEffect(() => {
    if (shown) useSummaryStore.setState({ hasMessages });
  }, [hasMessages, shown]);
  useEffect(() => () => useSummaryStore.setState({ sources: [], hasMessages: false }), []);
  return null;
}

export const SUMMARY_PREVIEW_ROWS = 5;

// The sidebar's own pieces: nav rows (sidebar-nav-btn), section labels that collapse with a chevron,
// a + that shows on hover (sidebar-header-action), and its "No projects yet" line for an empty one.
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

/** A sidebar section: its label collapses the rows (remembered), its + appears on hover. */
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
  /** Shown in place of rows, as the sidebar's "No projects yet". */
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
      // Only the remembered state is lost.
    }
  };
  return (
    // A hairline between sections, as between the run settings sections.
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
        // Information only, as Claude's folder row: no hover pill to promise a click.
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

/** The sidebar's "More" row, closing a list that has more than it shows. */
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

/** Closes the menu, then runs a composer action once the menu no longer covers the composer. */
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
  const connect = () => afterClose(onClose, () => useMcpServersDialogStore.getState().setOpen(true));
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

/** Claude's Memory row, on Studio's own switch: the composer + menu's Memory toggle. */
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
    // Mounted with the menu, so each open re-reads it.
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
    // As the + menu's item: off is account-wide; on also turns this chat back on.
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

type Tool = "search" | "code" | "mcp" | "research";

function EnvironmentSection({ onOpenSettings }: { onOpenSettings: () => void }) {
  const t = useT();
  const checkpoint = useChatRuntimeStore((state) => state.params.checkpoint);
  const variant = useChatRuntimeStore((state) => state.activeGgufVariant);
  const projectId = useChatRuntimeStore((state) => state.activeProjectId);
  const { projects } = useChatProjects();
  const project = projectId ? (projects.find((entry) => entry.id === projectId)?.name ?? null) : null;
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
        icon={summaryGlyph(DashboardCircleIcon)}
        label={checkpoint ? compareModelDisplayName(checkpoint) : t("chatFiles.summary.noModel")}
        meta={checkpoint ? variant : null}
        onClick={onOpenSettings}
      />
      {project ? <SummaryRow icon={summaryGlyph(ProjectIcon)} label={project} data="project" /> : null}
      <MemoryRow />
      <SummaryRow
        icon={summaryGlyph(WrenchIcon)}
        label={t("chatFiles.summary.tools")}
        meta={
          tools.length
            ? tools.map((tool) => t(`chatFiles.summary.${tool}`)).join(", ")
            : t("chatFiles.summary.toolsOff")
        }
        onClick={onOpenSettings}
      />
    </SummarySection>
  );
}

function ConnectorsSection({ onClose }: { onClose: () => void }) {
  const t = useT();
  const names = useEnabledMcpServersStore((state) => state.names);
  const open = () => afterClose(onClose, () => useMcpServersDialogStore.getState().setOpen(true));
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

/**
 * The header Summary's first page, after ChatGPT's (Outputs, Sources, each with a +) and Claude's
 * (Environment, Connectors). `outputs` rows come from the Files list, which owns opening them.
 */
export function ChatSummaryPage({
  outputs,
  onJump,
  onOpenSettings,
  onClose,
}: {
  outputs: ReactNode;
  onJump: (messageId: string) => void;
  onOpenSettings: () => void;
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
      <EnvironmentSection onOpenSettings={onOpenSettings} />
      <ConnectorsSection onClose={onClose} />
    </div>
  );
}
