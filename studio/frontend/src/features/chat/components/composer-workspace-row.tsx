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
import { isImeComposing } from "@/features/settings";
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
  Alert02Icon,
  Cancel01Icon,
  ComputerIcon,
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
  "flex h-[calc(28px*var(--ui-space-scale,1))] min-w-0 cursor-pointer select-none items-center gap-1.5 rounded-full px-2.5 font-medium transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-40";
const ROW_LABEL =
  "flex h-[calc(28px*var(--ui-space-scale,1))] min-w-0 items-center gap-1.5 px-1.5";
const MENU = "unsloth-plus-menu pill-menu-items";
const PICKER = `${MENU} workspace-picker-menu`;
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
    // Refused (a Studio folder, read-only, remote access on): the empty project and its managed folder go too.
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

/** The tools fall back to the managed folder until it is chosen again. */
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
    // After the menu's own focus; a touch screen would raise its keyboard over the list.
    if (!window.matchMedia("(hover: hover)").matches) return;
    const frame = requestAnimationFrame(() => input.current?.focus());
    return () => cancelAnimationFrame(frame);
  }, []);
  return (
    <div className="flex items-center gap-2 px-3 pt-1.5 pb-2">
      <HugeiconsIcon
        icon={Search01Icon}
        strokeWidth={1.75}
        className="size-4 shrink-0 text-muted-foreground"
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
        className="h-7 min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-muted-foreground"
      />
    </div>
  );
}

function NoMatches({ children }: { children: ReactNode }) {
  return <p className="px-3 py-2 text-sm text-muted-foreground">{children}</p>;
}

const MIN_MENU_ROOM = 260;

/** Under the pill, unless a composer docked at the bottom leaves no room there. */
function menuSide(trigger: HTMLElement | null): "top" | "bottom" {
  const rect = trigger?.getBoundingClientRect();
  if (!rect) return "bottom";
  const below = window.innerHeight - rect.bottom;
  return below < MIN_MENU_ROOM && rect.top > below ? "top" : "bottom";
}

/** Keys pressed on a row: typing goes back to the search box, and up from the first row does too. */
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
  // The menu's own type-ahead would jump to a row instead. The key itself lands in the box.
  event.stopPropagation();
  if (leaves) event.preventDefault();
  input.focus();
}

function PickerMenu({
  trigger,
  side,
  query,
  onQuery,
  placeholder,
  children,
  footer,
}: {
  trigger: RefObject<HTMLButtonElement | null>;
  side: "top" | "bottom";
  query: string;
  onQuery: (value: string) => void;
  placeholder: string;
  children: ReactNode;
  footer?: ReactNode;
}) {
  return (
    <DropdownMenuContent
      side={side}
      align="start"
      sideOffset={6}
      onKeyDownCapture={returnToSearch}
      // The side is settled as it opens: the list scrolls in that room rather than the menu flipping as it filters.
      avoidCollisions={false}
      collisionPadding={8}
      className={cn(PICKER, "w-[calc(280px*var(--ui-space-scale,1))]")}
      onCloseAutoFocus={(event) => {
        onQuery("");
        // Without this the browser treats focus returning from the search box as keyboard focus.
        event.preventDefault();
        trigger.current?.focus({
          preventScroll: true,
          focusVisible: false,
        } as FocusOptions);
      }}
    >
      <MenuSearch value={query} onChange={onQuery} placeholder={placeholder} />
      <DropdownMenuSeparator className="mt-0" />
      <div className="workspace-picker-list max-h-[calc(336px*var(--ui-space-scale,1))] min-h-0 flex-1 overflow-y-auto">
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

/** Only this machine is listed: tools run where Studio runs. */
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
  const [deviceQuery, setDeviceQuery] = useState("");
  const [projectQuery, setProjectQuery] = useState("");
  const [newProjectOpen, setNewProjectOpen] = useState(false);
  const [side, setSide] = useState<"top" | "bottom">("bottom");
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
  const deviceShown = matches(deviceName, deviceQuery);
  const DeviceIcon =
    device && device.platform !== "mac" ? ComputerIcon : LaptopIcon;

  const devicePill = isNew ? (
    <DropdownMenu
      onOpenChange={(open) => open && setSide(menuSide(deviceTrigger.current))}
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
      <PickerMenu
        trigger={deviceTrigger}
        side={side}
        query={deviceQuery}
        onQuery={setDeviceQuery}
        placeholder={t("chatComposer.workspace.workIn")}
      >
        {deviceShown ? (
          <DropdownMenuItem
            data-device-row=""
            title={t("chatComposer.workspace.hostTitle")}
          >
            <HugeiconsIcon icon={DeviceIcon} strokeWidth={2} />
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
          open && setSide(menuSide(projectTrigger.current))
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
          side={side}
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
          {listed.map((entry, index) => (
            <DropdownMenuItem
              key={entry.id}
              title={folderLabel(entry, managed)}
              // What Enter picks from the search box.
              className={cn(projectQuery.trim() && index === 0 && "bg-accent")}
              onSelect={() => {
                if (entry.id !== projectId) start(entry.id);
              }}
            >
              <HugeiconsIcon icon={ProjectIcon} strokeWidth={2} />
              <span className="min-w-0 flex-1 truncate">{entry.name}</span>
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
      className="relative z-20 mt-[calc(12px*var(--ui-space-scale,1))] flex min-w-0 items-center gap-1 px-[calc(6px*var(--ui-space-scale,1))] text-ui-13 text-muted-foreground"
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
