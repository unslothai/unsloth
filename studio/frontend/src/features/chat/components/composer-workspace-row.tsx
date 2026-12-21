// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { ProjectIcon } from "@/lib/project-icon";
import { MenuTickIcon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  Cancel01Icon,
  LaptopIcon,
  FolderSearchIcon,
  GitBranchIcon,
  PlusSignIcon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate, useRouterState } from "@tanstack/react-router";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import {
  type ReactNode,
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import {
  type StudioDevice,
  getStudioDevice,
  listChatProjects,
  setChatProjectWorkingFolderPath,
} from "../api/chat-api";
import { useChatProjectScope } from "../chat-project-scope";
import {
  createChatProject,
  deleteChatProject,
  useChatProjects,
} from "../hooks/use-chat-projects";
import { useInDetachedChat } from "../runtime-provider";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { ProjectRecord } from "../types";
import { openProjectFolderFiles } from "./chat-files-menu";
import { NewProjectDialog } from "./lazy-project-dialogs";
import {
  type WorkingFolderSelection,
  useCanChooseFolder,
  useFolderChoice,
} from "./working-folder-picker";

const RECENT_LIMIT = 8;

// The composer's pill buttons, a size down for the row beneath it.
const ROW_BUTTON =
  "flex h-[calc(28px*var(--ui-space-scale,1))] min-w-0 cursor-pointer select-none items-center gap-1.5 rounded-full px-2.5 font-medium transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-40";
const ROW_LABEL =
  "flex h-[calc(28px*var(--ui-space-scale,1))] min-w-0 items-center gap-1.5 px-1.5";
// Pill rows in a menu rounded to match, as the chat header's menus are.
const MENU = "unsloth-plus-menu pill-menu-items";
// The search box stays put; only the rows scroll, with the bar at the menu's edge.
const PICKER = `${MENU} workspace-picker-menu`;
const ROW_ICON = "size-[calc(14px*var(--ui-space-scale,1))] shrink-0";
// A long computer name gives way to the project beside it.
const DEVICE_NAME =
  "min-w-0 max-w-[calc(150px*var(--ui-space-scale,1))] truncate";

const sameFolder = (a: string, b: string) =>
  a.replace(/[\\/]+$/, "") === b.replace(/[\\/]+$/, "");

/** The project already on the folder, else a new one named after it; nothing is left behind if the folder is refused. */
export async function projectForFolder(
  selection: WorkingFolderSelection,
): Promise<ProjectRecord> {
  if ("token" in selection) {
    return createChatProject(
      selection.displayName,
      selection.token,
      undefined,
      { reuseExisting: true },
    );
  }
  const existing = (await listChatProjects()).find(
    (project) =>
      project.workingFolder &&
      sameFolder(project.workingFolder, selection.serverPath),
  );
  if (existing) return existing;
  const project = await createChatProject(selection.displayName);
  try {
    return await setChatProjectWorkingFolderPath(
      project.id,
      selection.serverPath,
    );
  } catch (error) {
    // Refused (a Studio folder, read-only, remote access on): the empty project and its managed folder go too.
    await deleteChatProject(project.id, { deleteFiles: true }).catch(
      () => undefined,
    );
    throw error;
  }
}

let deviceRequest: Promise<StudioDevice> | null = null;

/** This machine, asked once per page. */
function useStudioDevice(): StudioDevice | null {
  const [device, setDevice] = useState<StudioDevice | null>(null);
  useEffect(() => {
    let live = true;
    deviceRequest ??= getStudioDevice().catch((error) => {
      deviceRequest = null;
      throw error;
    });
    deviceRequest.then(
      (value) => {
        if (live) setDevice(value);
      },
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, []);
  return device;
}

/**
 * Starts the row's first icon where the composer's + glyph starts, whatever the interface scale
 * or layout, as Zeron lines its row up under the composer's first control.
 */
function useAlignWithPlus(rowRef: RefObject<HTMLDivElement | null>): void {
  useLayoutEffect(() => {
    const row = rowRef.current;
    const shell = row?.closest(".unsloth-composer-shell");
    if (!row || !shell) return;
    const align = () => {
      const glyph = shell.querySelector(".unsloth-composer-plus svg");
      const icon = row.querySelector("svg");
      if (!glyph || !icon) return;
      const delta =
        glyph.getBoundingClientRect().left - icon.getBoundingClientRect().left;
      if (Math.abs(delta) < 0.5) return;
      const current =
        Number.parseFloat(getComputedStyle(row).paddingInlineStart) || 0;
      row.style.paddingInlineStart = `${Math.max(0, current + delta)}px`;
    };
    align();
    const observer = new ResizeObserver(align);
    observer.observe(shell);
    return () => observer.disconnect();
  });
}

function Chevron() {
  return (
    <HugeiconsIcon
      icon={ChevronRightStandardIcon}
      strokeWidth={1.5}
      aria-hidden={true}
      className="size-[calc(13px*var(--ui-space-scale,1))] shrink-0 opacity-60 rtl:-scale-x-100"
    />
  );
}

function Tick() {
  return (
    <HugeiconsIcon
      icon={MenuTickIcon}
      strokeWidth={2}
      className="ml-auto size-4 shrink-0"
    />
  );
}

function folderLabel(project: ProjectRecord, managed: string): string {
  return project.workingFolderDisplay ?? project.workingFolder ?? managed;
}

const matches = (text: string, query: string) =>
  text.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase());

/** A submenu's search box: typing stays in the box, arrows and Escape still move through the menu. */
function MenuSearch({
  value,
  onChange,
  placeholder,
}: { value: string; onChange: (value: string) => void; placeholder: string }) {
  return (
    <div className="flex items-center gap-2 px-3 pt-1.5 pb-2">
      <HugeiconsIcon
        icon={Search01Icon}
        strokeWidth={1.75}
        className="size-4 shrink-0 text-muted-foreground"
      />
      <input
        type="text"
        value={value}
        aria-label={placeholder}
        placeholder={placeholder}
        autoComplete="off"
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (!["ArrowDown", "ArrowUp", "Escape", "Tab"].includes(event.key))
            event.stopPropagation();
        }}
        className="h-7 min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-muted-foreground"
      />
    </div>
  );
}

function NoMatches({ children }: { children: ReactNode }) {
  return <p className="px-3 py-2 text-sm text-muted-foreground">{children}</p>;
}

/** A pill's own menu: a search box on top, then its rows. */
function PickerMenu({
  trigger,
  query,
  onQuery,
  placeholder,
  children,
  footer,
}: {
  trigger: RefObject<HTMLButtonElement | null>;
  query: string;
  onQuery: (value: string) => void;
  placeholder: string;
  children: ReactNode;
  /** Actions pinned under the list, which scroll past them. */
  footer?: ReactNode;
}) {
  return (
    <DropdownMenuContent
      side="bottom"
      align="start"
      sideOffset={6}
      // Always under the pill: the list scrolls in the room below rather than the menu flipping up.
      avoidCollisions={false}
      collisionPadding={8}
      className={cn(PICKER, "w-[calc(280px*var(--ui-space-scale,1))]")}
      onCloseAutoFocus={(event) => {
        onQuery("");
        // Focus goes back to the pill without its keyboard ring: the search box had focus, so the
        // browser would otherwise treat the return as keyboard focus after a mouse pick.
        event.preventDefault();
        trigger.current?.focus({
          preventScroll: true,
          focusVisible: false,
        } as FocusOptions);
      }}
    >
      <MenuSearch value={query} onChange={onQuery} placeholder={placeholder} />
      <DropdownMenuSeparator className="mt-0" />
      <div className="workspace-picker-list min-h-0 flex-1 overflow-y-auto">
        {children}
      </div>
      {footer ? (
        <>
          <DropdownMenuSeparator />
          <div className="shrink-0">{footer}</div>
        </>
      ) : null}
    </DropdownMenuContent>
  );
}

const PILL = `${ROW_BUTTON} data-[state=open]:bg-accent data-[state=open]:text-foreground`;

/**
 * The row under the composer: where this chat works, as two pills, the device and the project,
 * each with its own menu. A new chat picks them; an open project chat shows them and opens its
 * folder in Files. A plain chat that has started shows nothing, as before. Only this machine is
 * listed: tools run where Studio runs.
 */
export function ComposerWorkspaceRow() {
  const t = useT();
  const navigate = useNavigate();
  const projectId = useChatProjectScope();
  // The address names an existing chat the moment it opens, before its messages arrive; the
  // thread itself reads as an empty new chat for those first frames.
  const openingChat = useRouterState({
    select: (state) =>
      Boolean((state.location.search as { thread?: unknown }).thread),
  });
  const emptyThread = useAuiState(
    ({ thread, threadListItem }) =>
      thread.isEmpty && !thread.isLoading && !threadListItem.remoteId,
  );
  const isNew = emptyThread && !openingChat;
  const detached = useInDetachedChat();
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const { projects } = useChatProjects();
  const canChoose = useCanChooseFolder();
  const device = useStudioDevice();
  const [deviceQuery, setDeviceQuery] = useState("");
  const [projectQuery, setProjectQuery] = useState("");
  const [newProjectOpen, setNewProjectOpen] = useState(false);
  const deviceTrigger = useRef<HTMLButtonElement | null>(null);
  const projectTrigger = useRef<HTMLButtonElement | null>(null);
  const project = projectId
    ? projects.find((entry) => entry.id === projectId)
    : undefined;
  const managed = t("projectDialog.workingFolder.managedFolder");

  const start = (id: string | null) => {
    const runtime = useChatRuntimeStore.getState();
    runtime.setActiveThreadId(null);
    runtime.setActiveProjectId(id);
    void navigate({ to: "/chat", search: id ? { project: id } : {} });
  };
  const rowRef = useRef<HTMLDivElement | null>(null);
  useAlignWithPlus(rowRef);
  const { picking, change, browser } = useFolderChoice({
    onChange: async (selection) => {
      if (selection) start((await projectForFolder(selection)).id);
    },
  });

  // A side chat works where its main chat does.
  if (detached || incognito || (!isNew && !project)) return null;
  const deviceName = device?.name || t("chatComposer.workspace.host");
  const branch =
    project?.workingFolderStatus === "ok" ? project.workingFolderBranch : null;
  const listed = [...projects]
    .filter((entry) => matches(entry.name, projectQuery))
    .sort((x, y) => y.updatedAt - x.updatedAt)
    .slice(0, RECENT_LIMIT);
  const deviceShown = matches(deviceName, deviceQuery);

  const devicePill = isNew ? (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          ref={deviceTrigger}
          data-composer-device-picker=""
          title={t("chatComposer.workspace.hostTitle")}
          className={PILL}
        >
          <HugeiconsIcon
            icon={LaptopIcon}
            strokeWidth={1.75}
            className={ROW_ICON}
          />
          <span className={DEVICE_NAME}>{deviceName}</span>
        </button>
      </DropdownMenuTrigger>
      <PickerMenu
        trigger={deviceTrigger}
        query={deviceQuery}
        onQuery={setDeviceQuery}
        placeholder={t("chatComposer.workspace.workIn")}
      >
        {deviceShown ? (
          <DropdownMenuItem
            data-device-row=""
            title={t("chatComposer.workspace.hostTitle")}
          >
            <HugeiconsIcon icon={LaptopIcon} strokeWidth={2} />
            <span className="min-w-0 flex-1 truncate">{deviceName}</span>
            <Tick />
          </DropdownMenuItem>
        ) : (
          <NoMatches>{t("chatComposer.workspace.noMatches")}</NoMatches>
        )}
      </PickerMenu>
    </DropdownMenu>
  ) : (
    <span className={ROW_LABEL} title={t("chatComposer.workspace.hostTitle")}>
      <HugeiconsIcon
        icon={LaptopIcon}
        strokeWidth={1.75}
        className={ROW_ICON}
      />
      <span className={DEVICE_NAME}>{deviceName}</span>
    </span>
  );

  const projectPill = isNew ? (
    // The X sits over the pill's icon while hovered; a sibling, since a button cannot hold one.
    <span className="group/project relative flex min-w-0 items-center">
      {project ? (
        <Tooltip>
          <TooltipPrimitive.Trigger asChild={true}>
            <button
              type="button"
              data-leave-project=""
              aria-label={t("chatComposer.workspace.noProject")}
              onClick={() => start(null)}
              className="absolute start-[calc(7px*var(--ui-space-scale,1))] top-1/2 z-10 flex size-5 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full bg-white text-black shadow-sm ring-1 ring-black/15 dark:bg-black dark:text-white dark:ring-white/20 opacity-0 transition-opacity group-hover/project:opacity-100 focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                className="size-3 stroke-[2.5px]"
              />
            </button>
          </TooltipPrimitive.Trigger>
          <TooltipContent side="top" sideOffset={6} className="tooltip-compact">
            {t("chatComposer.workspace.noProject")}
          </TooltipContent>
        </Tooltip>
      ) : null}
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            ref={projectTrigger}
            data-composer-project-picker=""
            disabled={picking}
            title={project ? folderLabel(project, managed) : undefined}
            // Washed out until a project is chosen, like a placeholder.
            className={cn(PILL, !project && "text-muted-foreground/60")}
          >
            <HugeiconsIcon
              icon={ProjectIcon}
              strokeWidth={1.75}
              className={cn(
                ROW_ICON,
                project && "transition-opacity group-hover/project:opacity-0",
              )}
            />
            <span className="truncate">
              {project?.name ?? t("chatComposer.workspace.chooseProject")}
            </span>
          </button>
        </DropdownMenuTrigger>
        <PickerMenu
          trigger={projectTrigger}
          query={projectQuery}
          onQuery={setProjectQuery}
          placeholder={t("chatComposer.workspace.searchProjects")}
          footer={
            <>
              <DropdownMenuItem onSelect={() => setNewProjectOpen(true)}>
                <HugeiconsIcon icon={PlusSignIcon} strokeWidth={2} />
                {t("projectsPage.newProject")}
              </DropdownMenuItem>
              {canChoose ? (
                <DropdownMenuItem onSelect={() => void change(true)}>
                  <HugeiconsIcon icon={FolderSearchIcon} strokeWidth={2} />
                  {t("chatComposer.workspace.openFolder")}
                </DropdownMenuItem>
              ) : null}
            </>
          }
        >
          {listed.map((entry) => (
            <DropdownMenuItem
              key={entry.id}
              title={folderLabel(entry, managed)}
              onSelect={() => {
                if (entry.id !== projectId) start(entry.id);
              }}
            >
              <HugeiconsIcon icon={ProjectIcon} strokeWidth={2} />
              <span className="min-w-0 flex-1 truncate">{entry.name}</span>
              {entry.id === projectId ? <Tick /> : null}
            </DropdownMenuItem>
          ))}
          {listed.length === 0 ? (
            <NoMatches>{t("chatComposer.workspace.noMatches")}</NoMatches>
          ) : null}
        </PickerMenu>
      </DropdownMenu>
    </span>
  ) : (
    <button
      type="button"
      data-composer-project-files=""
      title={project ? folderLabel(project, managed) : undefined}
      aria-label={t("chatComposer.workspace.browse", {
        name: project?.name ?? "",
      })}
      onClick={openProjectFolderFiles}
      className={ROW_BUTTON}
    >
      <HugeiconsIcon
        icon={ProjectIcon}
        strokeWidth={1.75}
        className={ROW_ICON}
      />
      <span className="truncate">{project?.name}</span>
    </button>
  );

  return (
    <div
      role="group"
      aria-label={t("chatComposer.workspace.label")}
      ref={rowRef}
      data-composer-workspace=""
      // Above the composer box (z-10), so its shadow never dims the row.
      className="relative z-20 mt-[calc(12px*var(--ui-space-scale,1))] flex min-w-0 items-center gap-1 px-[calc(6px*var(--ui-space-scale,1))] text-ui-13 text-muted-foreground"
    >
      {devicePill}
      {projectPill}
      {branch ? (
        <span className={ROW_LABEL} title={branch}>
          <HugeiconsIcon
            icon={GitBranchIcon}
            strokeWidth={1.75}
            className={ROW_ICON}
          />
          <span className="truncate">{branch}</span>
        </span>
      ) : null}
      {browser}
      {newProjectOpen ? (
        <NewProjectDialog open={true} onOpenChange={setNewProjectOpen} />
      ) : null}
    </div>
  );
}
