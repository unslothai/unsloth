// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ListScrollbar } from "@/components/assistant-ui/composer-model-picker/list-scrollbar";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { isImeComposing } from "@/features/settings";
import { useT } from "@/i18n";
import { ProjectIcon } from "@/lib/project-icon";
import { MenuTickIcon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  Alert02Icon,
  Cancel01Icon,
  ComputerIcon,
  LaptopIcon,
  FolderSearchIcon,
  PlusSignIcon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { GitBranchIcon } from "lucide-react";
import { useNavigate, useRouterState } from "@tanstack/react-router";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import {
  type KeyboardEvent as ReactKeyboardEvent,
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
import { sameFolder } from "../lib/folder-path";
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

const ROW_BUTTON =
  "flex h-[calc(24px*var(--ui-space-scale,1))] min-w-0 cursor-pointer select-none items-center gap-1.5 rounded-full px-2.5 font-medium transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-40";
const ROW_LABEL =
  "flex h-[calc(24px*var(--ui-space-scale,1))] min-w-0 items-center gap-1.5 px-1.5";
const PICKER = "unsloth-plus-menu workspace-picker-menu";
const PICKER_ICON = "workspace-picker-icon";
// Fewer than this are quicker to read than to search.
const SEARCH_FROM = 6;
const ROW_ICON = "size-[calc(14px*var(--ui-space-scale,1))] shrink-0";
const DEVICE_NAME =
  "min-w-0 max-w-[calc(150px*var(--ui-space-scale,1))] truncate";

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
    // Refused (an Unsloth folder, read-only, remote access on): the empty project and its managed folder go too.
    await deleteChatProject(project.id, { deleteFiles: true }).catch(
      () => undefined,
    );
    throw error;
  }
}

let deviceRequest: Promise<StudioDevice> | null = null;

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

const HALF_STROKE = 0.5;

/** Where an icon's drawing starts: its box has a margin of its own, and each icon a different one. */
function inkStart(svg: Element): number {
  const shapes = [...svg.children].map(
    (shape) => shape.getBoundingClientRect().left,
  );
  return Math.min(...shapes);
}

function useAlignWithPlus(rowRef: RefObject<HTMLDivElement | null>): void {
  useLayoutEffect(() => {
    const row = rowRef.current;
    const shell = row?.closest(".unsloth-composer-shell");
    if (!row || !shell) return;
    const align = () => {
      const glyph = shell.querySelector(".unsloth-composer-plus svg");
      const icon = row.querySelector("svg");
      if (!glyph || !icon) return;
      // The device's upright edge is a stroke, half of it outside the shape; the plus's arm ends flush.
      const delta = inkStart(glyph) + HALF_STROKE - inkStart(icon);
      if (Math.abs(delta) < 0.2) return;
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

const folderGone = (project: ProjectRecord): boolean =>
  Boolean(project.workingFolder) &&
  (project.workingFolderStatus ?? "ok") !== "ok";

const matches = (text: string, query: string) =>
  text.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase());

const menuRows = (from: Element): HTMLElement[] =>
  Array.from(
    from
      .closest('[role="menu"]')
      ?.querySelectorAll<HTMLElement>(
        '[role="menuitem"]:not([data-disabled])',
      ) ?? [],
  );

function MenuSearch({
  value,
  onChange,
  placeholder,
}: { value: string; onChange: (value: string) => void; placeholder: string }) {
  const input = useRef<HTMLInputElement | null>(null);
  useEffect(() => {
    if (!window.matchMedia("(hover: hover)").matches) return;
    const frame = requestAnimationFrame(() => input.current?.focus());
    return () => cancelAnimationFrame(frame);
  }, []);
  return (
    <div className="workspace-picker-search">
      <HugeiconsIcon
        icon={Search01Icon}
        strokeWidth={1.75}
        className={cn(PICKER_ICON, "text-muted-foreground")}
      />
      <input
        ref={input}
        data-menu-search=""
        type="text"
        value={value}
        aria-label={placeholder}
        placeholder={placeholder}
        autoComplete="off"
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (["Escape", "Tab"].includes(event.key)) return;
          event.stopPropagation();
          if (isImeComposing(event.nativeEvent)) return;
          const rows = menuRows(event.currentTarget);
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            rows.at(event.key === "ArrowDown" ? 0 : -1)?.focus();
          } else if (event.key === "Enter" && value.trim()) {
            event.preventDefault();
            rows.find((row) => row.closest(".workspace-picker-list"))?.click();
          }
        }}
        className="h-full min-w-0 flex-1 bg-transparent outline-none placeholder:text-muted-foreground"
      />
    </div>
  );
}

function Note({ children }: { children: ReactNode }) {
  return (
    <p className="workspace-picker-note text-muted-foreground">{children}</p>
  );
}

function PickerIcon({ icon }: { icon: IconSvgElement }) {
  return (
    <HugeiconsIcon icon={icon} strokeWidth={1.75} className={PICKER_ICON} />
  );
}

const MIN_MENU_ROOM = 260;

type Placement = { side: "top" | "bottom"; alignOffset: number };
const MENU_WIDTH = 272;
const EDGE = 8;

/** Fixed as it opens: searching shrinks the menu, which must not send it to the other side. */
function placeMenu(trigger: HTMLElement | null): Placement {
  const rect = trigger?.getBoundingClientRect();
  if (!rect) return { side: "bottom", alignOffset: 0 };
  const below = window.innerHeight - rect.bottom;
  const scale =
    Number.parseFloat(
      getComputedStyle(document.documentElement).getPropertyValue(
        "--ui-space-scale",
      ),
    ) || 1;
  const past = rect.left + MENU_WIDTH * scale + EDGE - window.innerWidth;
  return {
    side: below < MIN_MENU_ROOM && rect.top > below ? "top" : "bottom",
    alignOffset: -Math.max(0, Math.min(past, rect.left - EDGE)),
  };
}

function returnToSearch(event: ReactKeyboardEvent<HTMLDivElement>): void {
  const target = event.target as HTMLElement;
  if (target.matches("[data-menu-search]")) return;
  const types =
    event.key.length === 1 &&
    event.key !== " " &&
    !event.ctrlKey &&
    !event.metaKey &&
    !event.altKey;
  const leaves =
    event.key === "ArrowUp" && menuRows(event.currentTarget)[0] === target;
  if (!types && !leaves && event.key !== "Backspace") return;
  const input =
    event.currentTarget.querySelector<HTMLInputElement>("[data-menu-search]");
  if (!input) return;
  event.stopPropagation();
  if (leaves) event.preventDefault();
  input.focus();
}

function PickerMenu({
  trigger,
  placement,
  onClosed,
  children,
}: {
  trigger: RefObject<HTMLButtonElement | null>;
  placement: Placement;
  onClosed?: () => void;
  children: ReactNode;
}) {
  return (
    <DropdownMenuContent
      side={placement.side}
      alignOffset={placement.alignOffset}
      align="start"
      sideOffset={6}
      onKeyDownCapture={returnToSearch}
      avoidCollisions={false}
      collisionPadding={8}
      className={cn(PICKER, "w-[calc(272px*var(--ui-space-scale,1))]")}
      onCloseAutoFocus={(event) => {
        onClosed?.();
        // Without this the browser treats focus returning from the search box as keyboard focus.
        event.preventDefault();
        trigger.current?.focus({
          preventScroll: true,
          focusVisible: false,
        } as FocusOptions);
      }}
    >
      {children}
    </DropdownMenuContent>
  );
}

function PickerList({ children }: { children: ReactNode }) {
  const list = useRef<HTMLDivElement | null>(null);
  return (
    <div className="workspace-picker-scroll">
      <div ref={list} className="workspace-picker-list">
        {children}
      </div>
      <ListScrollbar target={list} edge={true} />
    </div>
  );
}

const PILL = `${ROW_BUTTON} data-[state=open]:bg-accent data-[state=open]:text-foreground`;

export function ComposerWorkspaceRow() {
  const t = useT();
  const navigate = useNavigate();
  const projectId = useChatProjectScope();
  // The address names an existing chat before its messages arrive; the thread reads as new until then.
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
  const [projectQuery, setProjectQuery] = useState("");
  const [newProjectOpen, setNewProjectOpen] = useState(false);
  const [placement, setPlacement] = useState<Placement>({
    side: "bottom",
    alignOffset: 0,
  });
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

  if (detached || incognito || (!isNew && !project)) return null;
  const deviceName = device?.name || t("chatComposer.workspace.host");
  const branch =
    project?.workingFolderStatus === "ok" ? project.workingFolderBranch : null;
  const listed = [...projects]
    .filter((entry) => matches(entry.name, projectQuery))
    .sort((x, y) => y.updatedAt - x.updatedAt);
  const searching = projectQuery.trim() !== "";
  // Two of one name in different folders are told apart by the folder's own name.
  const folderHint = (entry: ProjectRecord) => {
    const folder = folderLabel(entry, managed);
    const twin = projects.some(
      (other) =>
        other.name === entry.name && folderLabel(other, managed) !== folder,
    );
    return twin ? folder.split(/[\\/]/).filter(Boolean).pop() : undefined;
  };
  const DeviceIcon =
    device && device.platform !== "mac" ? ComputerIcon : LaptopIcon;

  const devicePill = isNew ? (
    <DropdownMenu
      onOpenChange={(open) =>
        open && setPlacement(placeMenu(deviceTrigger.current))
      }
    >
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          ref={deviceTrigger}
          data-composer-device-picker=""
          title={t("chatComposer.workspace.hostTitle")}
          className={PILL}
        >
          <HugeiconsIcon
            icon={DeviceIcon}
            strokeWidth={1.75}
            className={ROW_ICON}
          />
          <span className={DEVICE_NAME}>{deviceName}</span>
        </button>
      </DropdownMenuTrigger>
      <PickerMenu trigger={deviceTrigger} placement={placement}>
        <Note>{t("chatComposer.workspace.workIn")}</Note>
        <DropdownMenuItem
          data-device-row=""
          title={t("chatComposer.workspace.hostTitle")}
        >
          <PickerIcon icon={DeviceIcon} />
          <span className="min-w-0 flex-1 truncate">{deviceName}</span>
          <Tick />
        </DropdownMenuItem>
      </PickerMenu>
    </DropdownMenu>
  ) : (
    <span className={ROW_LABEL} title={t("chatComposer.workspace.hostTitle")}>
      <HugeiconsIcon
        icon={DeviceIcon}
        strokeWidth={1.75}
        className={ROW_ICON}
      />
      <span className={DEVICE_NAME}>{deviceName}</span>
    </span>
  );

  const projectPill = isNew ? (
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
      <DropdownMenu
        onOpenChange={(open) =>
          open && setPlacement(placeMenu(projectTrigger.current))
        }
      >
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            ref={projectTrigger}
            data-composer-project-picker=""
            disabled={picking}
            title={project ? folderLabel(project, managed) : undefined}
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
          placement={placement}
          onClosed={() => setProjectQuery("")}
        >
          {projects.length >= SEARCH_FROM ? (
            <>
              <MenuSearch
                value={projectQuery}
                onChange={setProjectQuery}
                placeholder={t("chatComposer.workspace.searchProjects")}
              />
              <DropdownMenuSeparator />
            </>
          ) : null}
          {listed.length > 0 ? (
            <PickerList>
              {listed.map((entry, index) => (
                <DropdownMenuItem
                  key={entry.id}
                  data-first-match={searching && index === 0 ? "" : undefined}
                  onSelect={() => {
                    if (entry.id !== projectId) start(entry.id);
                  }}
                >
                  <PickerIcon icon={ProjectIcon} />
                  <span className="max-w-[60%] shrink-0 truncate">{entry.name}</span>
                  <span className="workspace-picker-path min-w-0 flex-1 truncate text-ui-12">
                    {folderHint(entry)}
                  </span>
                  {folderGone(entry) ? (
                    <span
                      title={t("chatComposer.workspace.folderMissing")}
                      data-folder-gone=""
                      className="flex shrink-0 text-amber-600 dark:text-amber-400"
                    >
                      <HugeiconsIcon icon={Alert02Icon} strokeWidth={2} />
                      <span className="sr-only">
                        {t("chatComposer.workspace.folderMissing")}
                      </span>
                    </span>
                  ) : null}
                  {entry.id === projectId ? <Tick /> : null}
                </DropdownMenuItem>
              ))}
            </PickerList>
          ) : searching ? (
            <Note>{t("chatComposer.workspace.noMatches")}</Note>
          ) : null}
          {projects.length > 0 ? <DropdownMenuSeparator /> : null}
          <DropdownMenuItem onSelect={() => setNewProjectOpen(true)}>
            <PickerIcon icon={PlusSignIcon} />
            {t("projectsPage.newProject")}
          </DropdownMenuItem>
          {canChoose ? (
            <DropdownMenuItem onSelect={() => void change(true)}>
              <PickerIcon icon={FolderSearchIcon} />
              {t("chatComposer.workspace.openFolder")}
            </DropdownMenuItem>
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
      className={cn(
        "relative z-20 flex min-w-0 items-center gap-1 px-[calc(6px*var(--ui-space-scale,1))] text-ui-13 text-muted-foreground",
        // Under a started chat it sits at the window's foot, where room is short.
        isNew
          ? "mt-[calc(12px*var(--ui-space-scale,1))]"
          : "mt-[calc(6px*var(--ui-space-scale,1))] mb-[calc(-8px*var(--ui-space-scale,1))]",
      )}
    >
      {devicePill}
      {projectPill}
      {project && folderGone(project) ? (
        <span
          className={cn(ROW_LABEL, "text-amber-600 dark:text-amber-400")}
          title={folderLabel(project, managed)}
        >
          <HugeiconsIcon
            icon={Alert02Icon}
            strokeWidth={1.75}
            className={ROW_ICON}
          />
          <span className="truncate">
            {t("chatComposer.workspace.folderMissing")}
          </span>
        </span>
      ) : null}
      {branch ? (
        <span className={ROW_LABEL} title={branch}>
          <GitBranchIcon strokeWidth={1.75} className={ROW_ICON} aria-hidden={true} />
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
