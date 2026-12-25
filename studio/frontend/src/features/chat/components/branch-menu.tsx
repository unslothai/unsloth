// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  DropdownMenu,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { sandboxSessionIdFor } from "@/components/assistant-ui/sandbox-files";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { FolderGitIcon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { GitBranchIcon } from "lucide-react";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { listProjectFiles } from "../api/chat-api";
import {
  type GitBranch,
  gitBranches,
  gitOpenWorktree,
  gitSwitch,
} from "../api/project-git-api";
import { refreshChatProjects } from "../hooks/use-chat-projects";
import { gitErrorText } from "../lib/git-actions";
import { moveDraftFiles } from "../utils/draft-files";
import { projectPlaceOf, splitProjectPath } from "../utils/project-files";
import { unsentChatFiles } from "./chat-summary";
import { chatOnScreen, useStartInProject } from "./folder-chooser";
import { useGitAction, useReplyElsewhere, useReplyRunning } from "./git-common";
import {
  MenuSearch,
  Note,
  PILL,
  PickerIcon,
  PickerList,
  PickerMenu,
  type Placement,
  ROW_ICON,
  Tick,
  placeMenu,
} from "./workspace-picker";

const TYPING_MS = 150;

function useBranches(projectId: string, query: string) {
  const [read, setRead] = useState<{
    branches: GitBranch[];
    replying?: string[];
    error?: unknown;
  } | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(
      () =>
        gitBranches(projectId, query, controller.signal).then(
          ({ branches, replying }) => setRead({ branches, replying }),
          (error) => {
            if (!controller.signal.aborted) setRead({ branches: [], error });
          },
        ),
      query ? TYPING_MS : 0,
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [projectId, query]);
  return read;
}

/** A new worktree has no untracked files, so a chat keeps its own copy of those. */
async function filesAlsoIn(projectId: string, files: readonly File[]): Promise<File[]> {
  const found = await Promise.all(
    files.map(async (file) => {
      const place = projectPlaceOf(file);
      if (!place) return false;
      const { dir, name } = splitProjectPath(place.file);
      return listProjectFiles(projectId, dir, true).then(
        ({ entries }) => entries.some((entry) => entry.kind === "file" && entry.name === name),
        () => false,
      );
    }),
  );
  return files.filter((_, index) => found[index]);
}

function Branches({
  projectId,
  act,
}: {
  projectId: string;
  act: ReturnType<typeof useGitAction>["act"];
}) {
  const t = useT();
  const start = useStartInProject();
  const [typed, setTyped] = useState("");
  const query = typed.trim();
  const read = useBranches(projectId, query);
  const elsewhere = useReplyElsewhere(read?.replying);
  const running = useReplyRunning() || elsewhere;
  const name = query.replace(/\s+/g, "-");
  const branches = read?.branches ?? [];
  const isNew =
    name !== "" &&
    !branches.some(
      (entry) =>
        (entry.remote
          ? entry.name.slice(entry.remote.length + 1)
          : entry.name) === name,
    );

  const change = (body: Parameters<typeof gitSwitch>[1]) =>
    act(async () => {
      const { branch } = await gitSwitch(projectId, body);
      toast.success(t("chatExtras.git.switched", { branch }));
    });
  const openWorktree = (branch: string) =>
    act(async () => {
      const chat = chatOnScreen();
      const project = await gitOpenWorktree(projectId, branch);
      const files = await filesAlsoIn(project.id, chat.onScreen() ? unsentChatFiles() : []);
      if (chat.onScreen()) {
        moveDraftFiles(files, sandboxSessionIdFor(undefined, projectId)!, sandboxSessionIdFor(undefined, project.id)!);
      }
      refreshChatProjects();
      await start(project.id, chat);
      toast.success(
        t("chatExtras.git.worktreeReady", {
          path: project.workingFolderDisplay ?? project.name,
        }),
      );
    });
  const pick = ({ name: picked, current, worktree, remote }: GitBranch) => {
    if (current) return;
    if (worktree) void openWorktree(picked);
    else if (remote)
      void change({ name: picked.slice(remote.length + 1), remote });
    else void change({ name: picked });
  };

  const rows: ReactNode[] = branches.map((entry, index) => (
    <DropdownMenuItem
      key={`${entry.remote ?? ""}:${entry.name}`}
      data-branch={entry.name}
      data-first-match={query && index === 0 ? "" : undefined}
      disabled={running && !entry.worktree && !entry.current}
      title={entry.worktree ?? entry.name}
      onSelect={() => pick(entry)}
    >
      <GitBranchIcon
        strokeWidth={1.75}
        className="workspace-picker-icon"
        aria-hidden={true}
      />
      <span className="min-w-0 flex-1 truncate">{entry.name}</span>
      {entry.worktree ? (
        <span className="workspace-picker-path shrink-0 text-ui-12">
          {t("chatExtras.git.inWorktree")}
        </span>
      ) : null}
      {entry.current ? <Tick /> : null}
    </DropdownMenuItem>
  ));
  if (isNew && read)
    rows.push(
      <DropdownMenuItem
        key="new-branch"
        data-new-branch=""
        data-first-match={rows.length === 0 ? "" : undefined}
        disabled={running}
        onSelect={() => void change({ name, create: true })}
      >
        <PickerIcon icon={PlusSignIcon} />
        <span className="min-w-0 truncate">
          {t("chatExtras.git.createBranch", { name })}
        </span>
      </DropdownMenuItem>,
      <DropdownMenuItem
        key="new-worktree"
        data-new-worktree=""
        onSelect={() => void openWorktree(name)}
      >
        <PickerIcon icon={FolderGitIcon} />
        <span className="min-w-0 truncate">
          {t("chatExtras.git.createWorktree", { name })}
        </span>
      </DropdownMenuItem>,
    );

  return (
    <>
      <MenuSearch
        value={typed}
        onChange={setTyped}
        placeholder={t("chatExtras.git.branchSearch")}
      />
      <DropdownMenuSeparator />
      {rows.length > 0 ? (
        <PickerList>{rows}</PickerList>
      ) : (
        <Note>
          {read ? (
            read.error ? (
              gitErrorText(read.error, t).title
            ) : (
              t("chatExtras.git.noCommits")
            )
          ) : (
            <Spinner className="size-3.5" />
          )}
        </Note>
      )}
      <DropdownMenuSeparator />
      <p className="px-3 py-1.5 text-ui-12 text-pretty text-muted-foreground">
        {running
          ? t("chatExtras.git.waitForReply")
          : t("chatExtras.git.worktreeHint")}
      </p>
    </>
  );
}

export function BranchMenu({
  projectId,
  branch,
  className,
}: { projectId: string; branch: string | null; className?: string }) {
  const t = useT();
  const trigger = useRef<HTMLButtonElement | null>(null);
  const [placement, setPlacement] = useState<Placement>({
    side: "bottom",
    alignOffset: 0,
  });
  const { busy, act } = useGitAction();
  const label = branch ?? t("chatExtras.git.noBranch");
  return (
    <DropdownMenu
      onOpenChange={(open) => open && setPlacement(placeMenu(trigger.current))}
    >
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          ref={trigger}
          data-branch-menu=""
          disabled={busy}
          title={label}
          aria-label={t("chatExtras.git.branch", { name: label })}
          className={cn(PILL, className)}
        >
          {busy ? (
            <Spinner className={ROW_ICON} />
          ) : (
            <GitBranchIcon
              strokeWidth={1.75}
              className={ROW_ICON}
              aria-hidden={true}
            />
          )}
          <span className="truncate">{label}</span>
        </button>
      </DropdownMenuTrigger>
      <PickerMenu trigger={trigger} placement={placement}>
        <Branches projectId={projectId} act={act} />
      </PickerMenu>
    </DropdownMenu>
  );
}
