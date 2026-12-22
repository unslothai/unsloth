// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  DropdownMenuItem,
  DropdownMenuSeparator,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { useLocale, useT } from "@/i18n";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { ArrowTurnBackwardIcon } from "@hugeicons/core-free-icons";
import { useEffect, useState } from "react";
import { type GitCommit, type GitState, gitLog } from "../api/project-git-api";
import { timeAgo } from "../lib/time-ago";
import { MenuIcon, MoreMenu } from "./edits";
import { undoLastCommit, useGitAction } from "./git-common";

export function GitHistory({
  projectId,
  state,
  refresh,
  running,
  onPick,
}: {
  projectId: string;
  state: GitState | null;
  refresh: string;
  running: boolean;
  onPick: (commit: GitCommit) => void;
}) {
  const t = useT();
  const locale = useLocale();
  const { act, busy } = useGitAction();
  const [commits, setCommits] = useState<GitCommit[] | null>(null);
  const [more, setMore] = useState(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh only asks again
  useEffect(() => {
    const controller = new AbortController();
    gitLog(projectId, 0, controller.signal).then(
      (read) => {
        setCommits(read.commits);
        setMore(read.more);
      },
      () => {
        if (!controller.signal.aborted) setCommits((last) => last ?? []);
      },
    );
    return () => controller.abort();
  }, [projectId, refresh]);
  if (!commits?.length)
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {commits ? (
          t("chatExtras.git.noCommits")
        ) : (
          <Spinner className="size-5" />
        )}
      </div>
    );
  const loadMore = () =>
    act(async () => {
      const read = await gitLog(projectId, commits.length);
      setCommits([...commits, ...read.commits]);
      setMore(read.more);
    });
  return (
    <ul className="min-h-0 flex-1 overflow-y-auto p-1.5">
      {commits.map((commit) => (
        <li
          key={commit.sha}
          data-commit={commit.sha}
          className="flex items-center rounded-2xl pe-1.5 transition-colors hover:bg-accent"
        >
          <button
            type="button"
            onClick={() => onPick(commit)}
            className="flex min-w-0 flex-1 cursor-pointer flex-col rounded-2xl px-3 py-1.5 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none"
          >
            <span dir="auto" className="w-full truncate text-ui-13">
              {commit.subject}
            </span>
            <span className="flex w-full min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
              <span className="min-w-0 truncate">{commit.author}</span>
              <span className="shrink-0">
                {timeAgo(locale, commit.date * 1000)}
              </span>
              {commit.local ? (
                <span className="shrink-0">
                  · {t("chatExtras.git.notPushed")}
                </span>
              ) : null}
            </span>
          </button>
          <MoreMenu>
            <DropdownMenuItem
              onSelect={() =>
                void copyToClipboard(commit.sha).then((copied) =>
                  copied
                    ? toast.success(t("chatExtras.git.idCopied"))
                    : toast.error(t("linkMenu.copyFailed")),
                )
              }
            >
              <MenuIcon icon={Copy01Icon} />
              {t("chatExtras.git.copyId")}
            </DropdownMenuItem>
            {state?.last?.undoable && state.last.sha === commit.sha ? (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  disabled={running || busy}
                  onSelect={() =>
                    void act(async () => {
                      await undoLastCommit(projectId, commit.sha);
                      toast.success(t("chatExtras.git.commitUndone"));
                    })
                  }
                >
                  <MenuIcon icon={ArrowTurnBackwardIcon} />
                  {t("chatExtras.git.undoCommit")}
                </DropdownMenuItem>
              </>
            ) : null}
          </MoreMenu>
        </li>
      ))}
      {more ? (
        <li className="flex justify-center py-2">
          <button
            type="button"
            disabled={busy}
            onClick={() => void loadMore()}
            className="cursor-pointer rounded-full px-3 py-1 text-xs text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          >
            {t("chatExtras.git.showMore")}
          </button>
        </li>
      ) : null}
    </ul>
  );
}
