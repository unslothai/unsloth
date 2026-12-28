// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  DropdownMenu,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useIsAccountOwner } from "@/features/auth";
import { useT } from "@/i18n";
import { ProjectIcon } from "@/lib/project-icon";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  Alert02Icon,
  ComputerIcon,
  LaptopIcon,
  FolderSearchIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { GitBranchIcon } from "lucide-react";
import { useRouterState } from "@tanstack/react-router";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import {
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { useChatProjectScope } from "../chat-project-scope";
import { useChatProjects } from "../hooks/use-chat-projects";
import { useStudioDevice } from "../hooks/use-studio-device";
import { useInDetachedChat } from "../runtime-provider";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { ProjectRecord } from "../types";
import { projectForFolder } from "../utils/open-folder-as-project";
import { BranchMenu } from "./branch-menu";
import { openProjectFolderFiles } from "./chat-files-menu";
import { NewProjectDialog } from "./lazy-project-dialogs";
import { chatOnScreen, useStartInProject } from "./folder-chooser";
import { useCanChooseFolder, useFolderChoice } from "./working-folder-picker";
import {
  MenuSearch,
  Note,
  PILL,
  PickerIcon,
  PickerList,
  PickerMenu,
  type Placement,
  ROW_BUTTON,
  ROW_ICON,
  Tick,
  placeMenu,
} from "./workspace-picker";

const ROW_LABEL =
  "flex h-[calc(24px*var(--ui-space-scale,1))] min-w-0 items-center gap-1.5 px-1.5";
const SEARCH_FROM = 6;
const DEVICE_NAME =
  "min-w-0 max-w-[calc(150px*var(--ui-space-scale,1))] truncate";

const HALF_STROKE = 0.5;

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

function folderLabel(project: ProjectRecord, managed: string): string {
  return project.workingFolderDisplay ?? project.workingFolder ?? managed;
}

const folderGone = (project: ProjectRecord): boolean =>
  Boolean(project.workingFolder) &&
  (project.workingFolderStatus ?? "ok") !== "ok";

const matches = (text: string, query: string) =>
  text.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase());

export function ComposerWorkspaceRow() {
  const t = useT();
  const projectId = useChatProjectScope();
  // The address names a chat before its messages arrive.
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
  const isOwner = useIsAccountOwner();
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

  const start = useStartInProject();
  const rowRef = useRef<HTMLDivElement | null>(null);
  useAlignWithPlus(rowRef);
  const { picking, change, browser } = useFolderChoice({
    onChange: async (selection) => {
      if (!selection) return;
      const chat = chatOnScreen();
      void start((await projectForFolder(selection)).id, chat);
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
              onClick={() => void start(null)}
              className={cn(
                ROW_ICON,
                "absolute start-2.5 top-1/2 z-10 flex -translate-y-1/2 cursor-pointer items-center justify-center rounded-full bg-muted-foreground text-accent opacity-0 transition-[opacity,background-color] after:absolute after:-inset-1.5 after:rounded-full hover:bg-foreground group-hover/project:opacity-100 focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
              )}
            >
              {/* Drawn at the circle's size, so the two share a centre at any scale. */}
              <svg viewBox="0 0 14 14" className="size-full" aria-hidden={true}>
                <path
                  d="M4.75 4.75L9.25 9.25M9.25 4.75L4.75 9.25"
                  stroke="currentColor"
                  strokeWidth={1.2}
                  strokeLinecap="round"
                />
              </svg>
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
                    if (entry.id !== projectId) void start(entry.id);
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
      {project && branch && isOwner ? (
        <BranchMenu projectId={project.id} branch={branch} />
      ) : branch ? (
        <span className={ROW_LABEL} title={branch}>
          <GitBranchIcon strokeWidth={1.75} className={ROW_ICON} aria-hidden={true} />
          <span className="truncate">{branch}</span>
        </span>
      ) : null}
      {browser}
      {newProjectOpen ? (
        <NewProjectDialog
          open={true}
          onOpenChange={setNewProjectOpen}
          onCreated={(created, { stayedOnRoute }) =>
            stayedOnRoute ? start(created.id) : undefined
          }
        />
      ) : null}
    </div>
  );
}
