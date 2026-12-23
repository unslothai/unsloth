// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Avatar, AvatarFallback, AvatarImage } from "@/components/ui/avatar";
import { Button } from "@/components/ui/button";
import {
  DropdownMenuItem,
  DropdownMenuSeparator,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { useDebouncedValue } from "@/hooks/use-debounced-value";
import { useLocale, useT } from "@/i18n";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { openExternalLink } from "@/lib/open-link";
import { titleWhenCut } from "@/lib/title-when-cut";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  ArrowTurnBackwardIcon,
  ArrowUp02Icon,
  CloudIcon,
  GitGraphIcon,
  GitPullRequestIcon,
  Refresh01Icon,
  Search01Icon,
  Tag01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { GitBranchIcon } from "lucide-react";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import {
  type GitCommit,
  type GitLog,
  type GitRef,
  type GitState,
  gitFetch,
  gitLog,
} from "../api/project-git-api";
import {
  type GraphEdge,
  type GraphRow,
  commitGraph,
  shortDate,
} from "../lib/commit-graph";
import { timeAgo } from "../lib/time-ago";
import { useDiffPrefsStore } from "../stores/diff-prefs-store";
import { rereadProject } from "./chat-files-menu";
import { MenuIcon, MoreMenu, RowAction } from "./edits";
import { undoLastCommit, useGitAction } from "./git-common";

const PAGE = 100;
const MOST_AT_ONCE = 1000;
const ROW = 30;
const LANE = 12;
const MAX_LANES = 8;
const LANE_COLORS = [
  "text-violet-500 dark:text-violet-400",
  "text-sky-500 dark:text-sky-400",
  "text-emerald-500 dark:text-emerald-400",
  "text-amber-500 dark:text-amber-400",
  "text-rose-500 dark:text-rose-400",
  "text-teal-500 dark:text-teal-400",
];
const laneColor = (color: number) => LANE_COLORS[color % LANE_COLORS.length];
const laneX = (lane: number) => LANE / 2 + lane * LANE;

function edgePath({ from, to, part }: GraphEdge): string {
  const top = part === "bottom" ? ROW / 2 : 0;
  const end = part === "top" ? ROW / 2 : ROW;
  const middle = (top + end) / 2;
  return `M${laneX(from)} ${top}C${laneX(from)} ${middle} ${laneX(to)} ${middle} ${laneX(to)} ${end}`;
}

function Graph({
  row,
  lanes,
  head,
}: { row: GraphRow; lanes: number; head: boolean }) {
  const width = lanes * LANE;
  return (
    <svg
      aria-hidden="true"
      data-commit-graph=""
      viewBox={`0 0 ${width} ${ROW}`}
      preserveAspectRatio="none"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      style={{ width: `calc(${width}px * var(--ui-space-scale, 1))` }}
      className="h-full shrink-0 overflow-visible"
    >
      {row.edges
        .filter(({ from, to }) => from < lanes && to < lanes)
        .map((edge) => (
          <path
            key={`${edge.part}${edge.from}-${edge.to}`}
            d={edgePath(edge)}
            className={laneColor(edge.color)}
          />
        ))}
      {row.lane < lanes ? (
        <g className={laneColor(row.color)}>
          {head ? (
            <circle
              cx={laneX(row.lane)}
              cy={ROW / 2}
              r={5}
              className="fill-background"
            />
          ) : null}
          <circle
            cx={laneX(row.lane)}
            cy={ROW / 2}
            r={2.75}
            fill="currentColor"
            stroke="none"
          />
        </g>
      ) : null}
    </svg>
  );
}

const CHIP =
  "flex h-[calc(20px*var(--ui-space-scale,1))] min-w-0 items-center gap-1 rounded-full px-2 text-ui-11";
const REF_LOOK = {
  head: {
    icon: null,
    tone: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  },
  branch: { icon: null, tone: "bg-muted text-muted-foreground" },
  remote: {
    icon: CloudIcon,
    tone: "bg-sky-500/10 text-sky-700 dark:text-sky-400",
  },
  tag: {
    icon: Tag01Icon,
    tone: "bg-amber-500/10 text-amber-700 dark:text-amber-400",
  },
};

function Refs({ refs }: { refs: GitRef[] }) {
  const [first, ...rest] = refs;
  if (!first) return null;
  const { icon, tone } = REF_LOOK[first.kind];
  return (
    <span className="flex min-w-0 max-w-[calc(150px*var(--ui-space-scale,1))] items-center gap-1">
      <span data-ref={first.kind} title={first.name} className={cn(CHIP, tone)}>
        {icon ? (
          <HugeiconsIcon
            icon={icon}
            strokeWidth={2}
            className="size-3 shrink-0"
          />
        ) : (
          <GitBranchIcon
            aria-hidden="true"
            strokeWidth={2}
            className="size-3 shrink-0"
          />
        )}
        <span className="min-w-0 truncate">{first.name}</span>
      </span>
      {rest.length ? (
        <span
          title={rest.map(({ name }) => name).join("\n")}
          className={cn(CHIP, "shrink-0 bg-muted px-1.5 text-muted-foreground")}
        >
          +{rest.length}
        </span>
      ) : null}
    </span>
  );
}

function Face({ commit }: { commit: GitCommit }) {
  return (
    <Avatar
      title={commit.author}
      className="size-[calc(18px*var(--ui-space-scale,1))]"
    >
      {commit.avatar ? (
        <AvatarImage
          src={commit.avatar}
          alt={commit.author}
          referrerPolicy="no-referrer"
        />
      ) : null}
      <AvatarFallback className="text-ui-10 uppercase">
        {Array.from(commit.author.trim())[0] ?? "?"}
      </AvatarFallback>
    </Avatar>
  );
}

// Whole pixels high, or the lines would show a seam between rows.
const ROW_HEIGHT = "h-[round(calc(30px*var(--ui-space-scale,1)),1px)]";
// The menu takes the place of the last detail while a row is pointed at.
const GIVES_WAY =
  "group-hover/commit:invisible group-focus-within/commit:invisible group-data-menu/commit:invisible";

const CommitRow = memo(function CommitRow({
  commit,
  graph,
  lanes,
  github,
  onPick,
  onUndo,
}: {
  commit: GitCommit;
  graph: GraphRow | undefined;
  lanes: number;
  github: string | null;
  onPick: (commit: GitCommit) => void;
  onUndo?: (commit: GitCommit) => void;
}) {
  const t = useT();
  const locale = useLocale();
  const at = commit.date * 1000;
  const [menu, setMenu] = useState(false);
  return (
    <li
      data-commit={commit.sha}
      data-menu={menu || undefined}
      className={cn(
        "group/commit flex items-center gap-2 rounded-full ps-1.5 pe-2.5 transition-colors hover:bg-accent data-menu:bg-accent",
        ROW_HEIGHT,
      )}
    >
      {graph ? (
        <Graph
          row={graph}
          lanes={lanes}
          head={commit.refs[0]?.kind === "head"}
        />
      ) : null}
      <button
        type="button"
        onClick={() => onPick(commit)}
        onMouseEnter={titleWhenCut(commit.subject)}
        className="flex h-full min-w-[40%] flex-1 cursor-pointer items-center rounded-full px-1 text-start text-ui-13 focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none"
      >
        <span dir="auto" className="min-w-0 flex-1 truncate">
          {commit.pull
            ? commit.subject.replace(/\s*\(#\d+\)$/, "")
            : commit.subject}
        </span>
      </button>
      <Refs refs={commit.refs} />
      {commit.pull && github ? (
        <button
          type="button"
          data-pull={commit.pull}
          title={t("chatExtras.git.openPull", { number: commit.pull })}
          aria-label={t("chatExtras.git.openPull", { number: commit.pull })}
          onClick={() =>
            openExternalLink(`https://github.com/${github}/pull/${commit.pull}`)
          }
          className={cn(
            CHIP,
            "hidden shrink-0 cursor-pointer bg-muted text-muted-foreground tabular-nums transition-colors hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none @min-[420px]:flex",
          )}
        >
          <HugeiconsIcon
            icon={GitPullRequestIcon}
            strokeWidth={2}
            className="size-3 shrink-0"
          />
          {commit.pull}
        </button>
      ) : null}
      {commit.local ? (
        <span
          role="img"
          title={t("chatExtras.git.notPushed")}
          aria-label={t("chatExtras.git.notPushed")}
          className="shrink-0 text-muted-foreground"
        >
          <HugeiconsIcon
            icon={ArrowUp02Icon}
            strokeWidth={2}
            className="size-3"
          />
        </span>
      ) : null}
      <Face commit={commit} />
      <span className="relative flex shrink-0 items-center gap-2 pb-px text-xs text-muted-foreground">
        <time
          dateTime={new Date(at).toISOString()}
          title={timeAgo(locale, at) || undefined}
          className={cn(
            "min-w-[calc(38px*var(--ui-space-scale,1))] text-end whitespace-nowrap tabular-nums",
            "@max-[520px]:group-hover/commit:invisible @max-[520px]:group-focus-within/commit:invisible @max-[520px]:group-data-menu/commit:invisible",
          )}
        >
          {shortDate(locale, at)}
        </time>
        <span className={cn("hidden font-mono @min-[520px]:block", GIVES_WAY)}>
          {commit.sha.slice(0, 7)}
        </span>
        <span className="opacity-0 group-hover/commit:opacity-100 group-focus-within/commit:opacity-100 group-data-menu/commit:opacity-100 [@media(hover:hover)]:absolute [@media(hover:hover)]:-end-1 [@media(hover:none)]:opacity-100">
          <MoreMenu onOpenChange={setMenu}>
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
            {onUndo ? (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem onSelect={() => onUndo(commit)}>
                  <MenuIcon icon={ArrowTurnBackwardIcon} />
                  {t("chatExtras.git.undoCommit")}
                </DropdownMenuItem>
              </>
            ) : null}
          </MoreMenu>
        </span>
      </span>
    </li>
  );
});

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
  const every = useDiffPrefsStore((prefs) => prefs.everyBranch);
  const [typed, setTyped] = useState("");
  const query = useDebouncedValue(typed.trim(), 200);
  const of = JSON.stringify([projectId, every, query]);
  const [log, setLog] = useState<
    (GitLog & { of: string; failed?: boolean }) | null
  >(null);
  const shown = useRef(log);
  shown.current = log;
  const shownHead = useRef(state?.head);
  shownHead.current = state?.head;

  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh only asks again
  useEffect(() => {
    const controller = new AbortController();
    const last = shown.current;
    const loaded = last?.of === of ? last.commits.length : 0;
    const limit = Math.min(MOST_AT_ONCE, Math.max(PAGE, loaded));
    gitLog(projectId, { skip: 0, limit, query, every }, controller.signal).then(
      (read) => setLog({ ...read, of }),
      (error) => {
        if (controller.signal.aborted || loaded) return;
        setLog({
          // Git also refuses to read a repository that has no commit.
          failed: Boolean(shownHead.current) || error?.code !== "changed",
          commits: [],
          more: false,
          total: null,
          compared: null,
          github: null,
          of,
        });
      },
    );
    return () => controller.abort();
  }, [of, refresh]);

  const commits = log?.commits;
  const { rows, lanes } = useMemo(() => commitGraph(commits ?? []), [commits]);
  const searched = log !== null && JSON.parse(log.of)[2] !== "";

  const end = useRef<HTMLLIElement>(null);
  const skip = log?.more ? log.commits.length : 0;
  useEffect(() => {
    const mark = end.current;
    if (!skip || !mark || shown.current?.of !== of) return;
    const controller = new AbortController();
    const watcher = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        watcher.disconnect();
        gitLog(
          projectId,
          { skip, limit: PAGE, query, every },
          controller.signal,
        ).then(
          (read) =>
            setLog((now) =>
              now?.of === of && now.commits.length === skip
                ? {
                    ...now,
                    commits: [...now.commits, ...read.commits],
                    more: read.more,
                  }
                : now,
            ),
          () => undefined,
        );
      },
      { rootMargin: "600px" },
    );
    watcher.observe(mark);
    return () => {
      watcher.disconnect();
      controller.abort();
    };
  }, [skip, of, projectId, query, every]);

  const undo = (commit: GitCommit) =>
    void act(async () => {
      await undoLastCommit(projectId, commit.sha);
      toast.success(t("chatExtras.git.commitUndone"));
    });
  const compared = log?.compared;
  return (
    <>
      <div className="flex h-[calc(40px*var(--ui-space-scale,1))] shrink-0 items-center gap-1 border-b border-border/70 ps-3.5 pe-1.5">
        <HugeiconsIcon
          icon={Search01Icon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0 text-muted-foreground"
        />
        <input
          type="text"
          aria-label={t("chatExtras.git.searchCommits")}
          placeholder={t("chatExtras.git.searchCommits")}
          autoComplete="off"
          autoCapitalize="off"
          autoCorrect="off"
          spellCheck={false}
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
          onKeyDown={(event) => {
            if (event.key !== "Escape" || !typed) return;
            event.preventDefault();
            setTyped("");
          }}
          className="h-full min-w-0 flex-1 bg-transparent ps-1.5 text-ui-13 outline-none placeholder:text-muted-foreground"
        />
        {log?.total ? (
          <span
            data-commit-count=""
            className="hidden shrink-0 pe-1 text-xs text-muted-foreground tabular-nums @min-[420px]:block"
          >
            {t("chatExtras.git.commitCount", {
              count: new Intl.NumberFormat(locale).format(log.total),
            })}
          </span>
        ) : null}
        {compared && (compared.ahead || compared.behind) ? (
          <span
            data-compared=""
            dir="ltr"
            title={t("chatExtras.git.compared", compared)}
            className={cn(CHIP, "shrink-0 gap-1.5 bg-muted tabular-nums")}
          >
            <span className="text-muted-foreground">↑{compared.ahead}</span>
            <span
              className={
                compared.behind
                  ? "text-amber-700 dark:text-amber-400"
                  : "text-muted-foreground"
              }
            >
              ↓{compared.behind}
            </span>
          </span>
        ) : null}
        <RowAction
          icon={GitGraphIcon}
          label={t("chatExtras.git.everyBranch")}
          pressed={every}
          onClick={() => useDiffPrefsStore.setState({ everyBranch: !every })}
        />
        <RowAction
          icon={Refresh01Icon}
          label={t(
            state?.remote ? "chatExtras.git.checkRemote" : "browser.reload",
          )}
          busy={busy}
          onClick={() =>
            state?.remote
              ? void act(() => gitFetch(projectId))
              : rereadProject()
          }
        />
      </div>
      {log && commits?.length ? (
        <ul className="min-h-0 flex-1 overflow-y-auto p-1.5">
          {commits.map((commit, index) => (
            <CommitRow
              key={commit.sha}
              commit={commit}
              graph={searched ? undefined : rows[index]}
              lanes={Math.min(lanes, MAX_LANES)}
              github={log.github}
              onPick={onPick}
              onUndo={
                state?.last?.undoable &&
                state.last.sha === commit.sha &&
                !running &&
                !busy
                  ? undo
                  : undefined
              }
            />
          ))}
          {log.more ? (
            <li ref={end} className="flex justify-center py-2">
              <Spinner className="size-4" />
            </li>
          ) : null}
        </ul>
      ) : (
        <div className="flex min-h-0 flex-1 items-center justify-center p-6 text-center text-sm text-muted-foreground">
          {log?.failed ? (
            <div
              data-history-failed=""
              className="flex flex-col items-center gap-2"
            >
              {t("auth.loadFailed")}
              <Button
                type="button"
                variant="secondary"
                size="xs"
                onClick={rereadProject}
              >
                {t("browser.reload")}
              </Button>
            </div>
          ) : commits ? (
            t(
              searched
                ? "chatExtras.git.noneFound"
                : "chatExtras.git.noCommits",
            )
          ) : (
            <Spinner className="size-5" />
          )}
        </div>
      )}
    </>
  );
}
