// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { findChatOutputTarget } from "@/components/assistant-ui/chat-output-target";
import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import { DiffView } from "@/components/diff-view";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Checkbox } from "@/components/ui/checkbox";
import { Spinner } from "@/components/ui/spinner";
import { type WatchNear, watchNear } from "@/hooks/watch-near";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { ContractArrowsIcon, ExpandArrowsIcon } from "@/lib/expand-icons";
import { LineWrapIcon } from "@/lib/hugeicons-derived";
import { MenuTickIcon } from "@/lib/tick-icon";
import { titleWhenCut } from "@/lib/title-when-cut";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  ArrowLeft01Icon,
  ArrowRight02Icon,
  ArrowTurnBackwardIcon,
  ArrowUpRight01Icon,
  BubbleChatIcon,
  Clock01Icon,
  FolderRemoveIcon,
  LayoutTwoColumnIcon,
  LeftToRightListBulletIcon,
  Refresh01Icon,
  Search01Icon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactNode,
  type RefObject,
  createContext,
  memo,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { shallow } from "zustand/shallow";
import {
  type ProjectChangeScope,
  type ProjectChangeStatus,
  type ProjectChanges,
  type ProjectFileDiff,
  getProjectChanges,
} from "../api/chat-api";
import {
  type GitCommit,
  gitDiscard,
  gitRemoveWorktree,
  gitRestore,
} from "../api/project-git-api";
import { useChatProjects } from "../hooks/use-chat-projects";
import {
  type EditedFile,
  stillChanged,
  unifiedDiff,
} from "../lib/chat-edits";
import {
  type FolderRead,
  afterFailedRead,
  commitChoice,
  gitErrorText,
  stillUnticked,
  untickedPlace,
} from "../lib/git-actions";
import { useChatEdits, useEditsStore } from "../stores/chat-edits-store";
import { useDiffPrefsStore } from "../stores/diff-prefs-store";
import { rereadProject } from "../stores/files-project-store";
import { reportMovedFiles } from "../utils/moved-files-toast";
import { splitProjectPath } from "../utils/project-files";
import { ChatFileIcon } from "./chat-file-icon";
import {
  openEditedFile,
  openProjectChange,
  readProjectDiff,
  readEditedFile,
  useFilesProjectId,
  useFilesProjectTurns,
} from "./chat-files-menu";
import { Counts, MenuIcon, MoreMenu, RowAction } from "./edits";
import {
  GitConfirm,
  type GitQuestion,
  LoadFailed,
  useAskedChanges,
  useGitAction,
  useGitState,
  useReplyElsewhere,
  useReplyRunning,
  useUnticked,
} from "./git-common";
import { type CommitChoice, GitDock } from "./git-dock";
import { GitHistory } from "./git-history";

const MAX_INLINE_LINES = 400;
const MAX_SOURCE_BYTES = 1024 * 1024;
const OPEN_UP_TO_LINES = 300;
const ROW_PX = 19;

type ChatScope = "chat" | "latest";
type Scope = ChatScope | ProjectChangeScope | "history";

const ofCommit = (scope: Scope) => scope.startsWith("commit:");
const folderScope = (scope: Scope): ProjectChangeScope | null =>
  scope === "chat" || scope === "latest" || scope === "history" ? null : scope;

type ChangedFile = {
  path: string;
  oldPath?: string;
  name: string;
  dir: string;
  status: ProjectChangeStatus;
  added: number;
  removed: number;
  edited?: EditedFile;
  diff?: string;
};

const STATUS_CLASS: Partial<Record<ProjectChangeStatus, string>> = {
  added: "text-emerald-700 dark:text-emerald-400",
  untracked: "text-emerald-700 dark:text-emerald-400",
  deleted: "text-red-700 dark:text-red-400",
  conflicted: "text-amber-700 dark:text-amber-400",
};

const placeOf = ({ edited, path }: ChangedFile) =>
  edited?.madeIn === undefined ? path : `@${edited.madeIn}/${path}`;

function editedFiles(edits: readonly EditedFile[]): ChangedFile[] {
  return stillChanged(edits).map((file) => ({
    path: file.path,
    name: file.name,
    dir: file.dir,
    status: file.net?.status === "deleted" ? "deleted" : file.created ? "added" : "modified",
    added: file.added,
    removed: file.removed,
    edited: file,
    diff: unifiedDiff(file),
  }));
}

function folderFiles(
  changes: ProjectChanges["changes"],
  edits: readonly EditedFile[],
): ChangedFile[] {
  return changes.map(({ path, oldPath, status, added = 0, removed = 0 }) => ({
    path,
    oldPath,
    ...splitProjectPath(path),
    status,
    added,
    removed,
    edited: edits.find((file) => file.path === path && file.madeIn === undefined),
  }));
}

/** An unchanged file stays the same object, so its row is not drawn again. */
function fileKeeper() {
  let known = new Map<string, ChangedFile>();
  return (files: ChangedFile[]): ChangedFile[] => {
    const kept = files.map((file) => {
      const was = known.get(placeOf(file));
      return was && shallow(was, file) ? was : file;
    });
    known = new Map(kept.map((file) => [placeOf(file), file]));
    return kept;
  };
}

function useFolderChanges(
  projectId: string | null,
  scope: ProjectChangeScope,
  refresh: string,
) {
  const [state, setState] = useState<FolderRead | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh only asks again
  useEffect(() => {
    if (!projectId) return;
    const controller = new AbortController();
    getProjectChanges(projectId, controller.signal, scope).then(
      (data) => setState({ projectId, scope, refresh, data }),
      () => {
        if (controller.signal.aborted) return;
        setState((last) => afterFailedRead(last, projectId, scope));
      },
    );
    return () => controller.abort();
  }, [projectId, scope, refresh]);
  return state?.projectId === projectId ? state : null;
}

type Asked = {
  refresh: string;
  /** The stamps are of this refresh, or there are none to wait for. */
  settled: boolean;
  stamps?: Record<string, string>;
};

/** A context, so that a new refresh does not draw every row again. */
const AskedContext = createContext<Asked>({ refresh: "", settled: false });

/** The refresh a diff is read for: at once while near; far away only for a file that changed. */
function useDiffRefresh(path: string, near: boolean) {
  const { refresh, settled, stamps } = useContext(AskedContext);
  const stamp = stamps?.[path];
  // The stamp is from before the diff is asked for, so a later change never passes for a known one.
  const [read, setRead] = useState({ refresh, checked: refresh, stamp });
  if (read.checked !== refresh && (near || settled)) {
    const same = settled && stamp !== undefined && stamp === read.stamp;
    setRead(
      same
        ? { ...read, checked: refresh }
        : { refresh, checked: refresh, stamp },
    );
  }
  const forget = useCallback(
    () => setRead((last) => ({ ...last, stamp: undefined })),
    [],
  );
  return { refresh: read.refresh, forget };
}

/** Draws nothing until first near. */
function WhenNear({
  path,
  watch,
  height,
  children,
}: {
  path: string;
  watch: WatchNear;
  height: number;
  children: (asked: ReturnType<typeof useDiffRefresh>) => ReactNode;
}) {
  const [near, setNear] = useState(false);
  const [seen, setSeen] = useState(false);
  if (near && !seen) setSeen(true);
  const asked = useDiffRefresh(path, near);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    return watch(ref.current, setNear);
  }, [watch]);
  return (
    <div ref={ref} style={seen ? undefined : { height }}>
      {seen ? children(asked) : null}
    </div>
  );
}

const HOLD_MS = 1200;

function holdInView(list: HTMLElement, place: string): void {
  const until = performance.now() + HOLD_MS;
  const stop = new AbortController();
  const step = () => {
    if (stop.signal.aborted) return;
    const row = list.querySelector(`[data-edits-file="${CSS.escape(place)}"]`);
    if (!row || performance.now() > until) return stop.abort();
    const off =
      row.getBoundingClientRect().top - list.getBoundingClientRect().top;
    if (Math.abs(off) > 1) list.scrollTop += off;
    requestAnimationFrame(step);
  };
  // A frame later, past the Enter that picked the file.
  requestAnimationFrame(() => {
    for (const input of ["wheel", "pointerdown", "touchmove", "keydown"])
      window.addEventListener(input, () => stop.abort(), {
        signal: stop.signal,
        passive: true,
      });
    step();
  });
}

function Message({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-10 items-center gap-2 px-3 py-2 text-xs text-muted-foreground">
      {children}
    </div>
  );
}

const FileDiff = memo(function FileDiff({
  projectId,
  file,
  scope,
  refresh,
  onFailed,
  on,
}: {
  projectId: string | null;
  file: ChangedFile;
  scope: Scope;
  refresh: string;
  /** Has the next refresh read it again, although the file is the same. */
  onFailed: () => void;
  on: RefObject<RowActions>;
}) {
  const t = useT();
  const { split, wrap, hideWhitespace } = useDiffPrefsStore();
  const [fetched, setFetched] = useState<ProjectFileDiff | "failed" | null>(
    null,
  );
  const [again, setAgain] = useState(0);
  const { path, diff: known } = file;
  const folder = folderScope(scope);
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh and again only ask again
  useEffect(() => {
    if (!folder || !projectId) return;
    const controller = new AbortController();
    readProjectDiff(projectId, path, folder, controller.signal).then(
      (read) =>
        setFetched((last) =>
          last && last !== "failed" && shallow(last, read) ? last : read,
        ),
      () => {
        if (controller.signal.aborted) return;
        setFetched("failed");
        onFailed();
      },
    );
    return () => controller.abort();
  }, [projectId, path, folder, refresh, again, onFailed]);
  const diff =
    known ?? (fetched && fetched !== "failed" ? fetched.diff : undefined);

  const [source, setSource] = useState<{ of: string; text: string } | null>(
    null,
  );
  const readSource = () => {
    if (diff === undefined) return;
    readEditedFile(projectId, path, file.edited?.madeIn)
      .then((blob) => (blob.size > MAX_SOURCE_BYTES ? "" : blob.text()))
      .catch(() => "")
      .then((text) => setSource({ of: diff, text }));
  };

  if (diff === undefined)
    return fetched === "failed" ? (
      <Message>
        {t("chatExtras.edits.loadFailed")}
        <button
          type="button"
          onClick={() => {
            setFetched(null);
            setAgain(again + 1);
          }}
          className="cursor-pointer rounded-full px-2.5 py-1 text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        >
          {t("browser.reload")}
        </button>
      </Message>
    ) : (
      <Message>
        <Spinner className="size-3" />
      </Message>
    );
  if (!diff)
    return (
      <Message>
        {fetched && fetched !== "failed" && fetched.binary
          ? t("chatExtras.edits.binary")
          : t(
              file.oldPath
                ? "chatExtras.edits.onlyRenamed"
                : known !== undefined && file.edited?.net?.diff === null
                  ? "chatExtras.edits.noLines"
                  : "chatExtras.edits.noChanges",
            )}
      </Message>
    );
  return (
    <div data-edits-diff="">
      <div className="overflow-x-auto overflow-y-hidden">
        <DiffView
          diff={diff}
          name={file.name}
          source={source?.of === diff ? source.text : undefined}
          onSource={
            file.status === "deleted" || ofCommit(scope) ? undefined : readSource
          }
          maxRows={MAX_INLINE_LINES}
          onMore={() => on.current.open(file)}
          wrap={wrap}
          split={split}
          hideWhitespace={hideWhitespace}
          className="py-0"
        />
      </div>
    </div>
  );
});

const pathsOf = ({ path, oldPath }: ChangedFile) =>
  oldPath ? [path, oldPath] : [path];

const pathTitle = ({ path, oldPath }: ChangedFile) =>
  oldPath ? `${oldPath} → ${path}` : path;

const STATUS_LETTER: Partial<Record<ProjectChangeStatus, string>> = {
  added: "A",
  untracked: "A",
  deleted: "D",
  renamed: "R",
};

function FileLabel({ file }: { file: ChangedFile }) {
  const t = useT();
  const listsEdits = file.diff !== undefined && !file.edited?.net;
  const letter = STATUS_LETTER[file.status];
  const old = file.oldPath && splitProjectPath(file.oldPath);
  return (
    <>
      <ChatFileIcon
        file={{
          id: file.path,
          name: file.name,
          kind: "file",
          messageId: null,
          prompt: null,
        }}
        className="size-3.5"
      />
      <span className="flex min-w-0 flex-1 items-baseline gap-1.5 text-ui-13">
        {old ? (
          <>
            <span
              dir="auto"
              data-edits-old-name=""
              className="min-w-0 truncate text-muted-foreground"
            >
              {old.dir === file.dir ? old.name : file.oldPath}
            </span>
            <HugeiconsIcon
              icon={ArrowRight02Icon}
              strokeWidth={1.75}
              className="size-3 shrink-0 self-center text-muted-foreground rtl:-scale-x-100"
            />
          </>
        ) : null}
        <span
          dir="auto"
          className={cn("min-w-0 truncate", STATUS_CLASS[file.status])}
        >
          {file.name}
        </span>
        {file.dir ? (
          <span className="min-w-0 shrink-[9999] truncate text-muted-foreground">
            {file.dir}
          </span>
        ) : null}
      </span>
      <span
        title={listsEdits ? t("chatExtras.edits.note") : undefined}
        className="flex shrink-0 items-center gap-1 pb-px text-xs"
      >
        {letter ? (
          <span aria-hidden={true} className={STATUS_CLASS[file.status]}>
            {letter}
          </span>
        ) : null}
        <Counts added={file.added} removed={file.removed} />
      </span>
    </>
  );
}

type RowActions = {
  toggle: (file: ChangedFile) => void;
  open: (file: ChangedFile) => void;
  tick: (file: ChangedFile, on: boolean) => void;
  discard: (file: ChangedFile) => void;
  jumpTo: (file: ChangedFile) => void;
};

/** `on` holds the newest actions; a tick or a fold draws only the rows it changes. */
const FileSection = memo(function FileSection({
  file,
  open,
  ticked,
  left,
  mayDiscard,
  projectId,
  scope,
  watch,
  on,
}: {
  file: ChangedFile;
  open: boolean;
  ticked?: boolean;
  left?: "secret" | "large";
  mayDiscard: boolean;
  projectId: string | null;
  scope: Scope;
  watch: WatchNear;
  on: RefObject<RowActions>;
}) {
  const t = useT();
  const show = () => {
    const last = file.edited?.edits.at(-1);
    if (!last) return;
    const toolCallId = last.id.slice(last.messageId.length + 1);
    requestJumpToMessage(last.messageId, (message) =>
      findChatOutputTarget(message, {
        partIndex: -1,
        toolCallId,
        edited: true,
      }),
    );
  };
  return (
    <li data-edits-file={placeOf(file)}>
      <div className="edits-row sticky top-0 z-10 flex h-[calc(30px*var(--ui-space-scale,1))] items-center pe-1.5">
        {ticked === undefined ? null : (
          <Checkbox
            data-tick={file.path}
            aria-label={t("chatExtras.git.include", { name: file.name })}
            title={left ? t(`chatExtras.git.${left}File`) : undefined}
            checked={ticked}
            onCheckedChange={(next) => on.current.tick(file, next === true)}
            className="ms-3"
          />
        )}
        <button
          type="button"
          aria-expanded={open}
          onClick={() => on.current.toggle(file)}
          onMouseEnter={titleWhenCut(pathTitle(file))}
          className={cn(
            "flex h-full min-w-0 flex-1 cursor-pointer items-center gap-2 pe-1.5 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none",
            ticked === undefined ? "ps-3" : "ps-2",
          )}
        >
          <HugeiconsIcon
            icon={ChevronRightStandardIcon}
            strokeWidth={1.75}
            className={cn(
              "size-3.5 shrink-0 text-muted-foreground transition-transform",
              open ? "rotate-90" : "rtl:-scale-x-100",
            )}
          />
          <FileLabel file={file} />
        </button>
        <RowAction
          icon={ArrowUpRight01Icon}
          label={t("chatExtras.edits.openFile")}
          onClick={() => on.current.open(file)}
        />
        <MoreMenu>
          {file.edited ? (
            <DropdownMenuItem onSelect={show}>
              <MenuIcon icon={BubbleChatIcon} />
              {t("chatExtras.edits.showInChat")}
            </DropdownMenuItem>
          ) : null}
          <DropdownMenuItem
            onSelect={() =>
              void copyToClipboard(file.path).then((copied) =>
                copied
                  ? toast.success(t("linkMenu.pathCopied"))
                  : toast.error(t("linkMenu.copyFailed")),
              )
            }
          >
            <MenuIcon icon={Copy01Icon} />
            {t("linkMenu.copyPath")}
          </DropdownMenuItem>
          {mayDiscard ? (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                variant="destructive"
                onSelect={() => on.current.discard(file)}
              >
                <MenuIcon icon={ArrowTurnBackwardIcon} />
                {t("chatExtras.git.discard")}
              </DropdownMenuItem>
            </>
          ) : null}
        </MoreMenu>
      </div>
      {open ? (
        <WhenNear
          path={file.path}
          watch={watch}
          height={
            Math.min(file.added + file.removed + 6, MAX_INLINE_LINES) * ROW_PX
          }
        >
          {({ refresh, forget }) => (
            <FileDiff
              projectId={projectId}
              file={file}
              scope={scope}
              refresh={ofCommit(scope) ? "" : refresh}
              onFailed={forget}
              on={on}
            />
          )}
        </WhenNear>
      ) : null}
    </li>
  );
});

const FileList = memo(function FileList({
  files,
  on,
}: { files: readonly ChangedFile[]; on: RefObject<RowActions> }) {
  const t = useT();
  const [query, setQuery] = useState("");
  const wanted = query.trim().toLocaleLowerCase();
  const found = files.filter((file) =>
    pathTitle(file).toLocaleLowerCase().includes(wanted),
  );
  return (
    <aside
      data-edits-list=""
      aria-label={t("chatExtras.edits.fileList")}
      className="flex w-full shrink-0 flex-col border-border/70 @min-[640px]:w-[38%] @min-[640px]:max-w-80 @min-[640px]:border-s"
    >
      <div className="m-2 flex h-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center gap-2 rounded-full bg-muted ps-3 pe-2">
        <HugeiconsIcon
          icon={Search01Icon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0 text-muted-foreground"
        />
        <input
          type="text"
          // biome-ignore lint/a11y/noAutofocus: opened to find a file by typing
          autoFocus={true}
          aria-label={t("chatExtras.edits.filter")}
          placeholder={t("chatExtras.edits.filter")}
          autoComplete="off"
          autoCapitalize="off"
          autoCorrect="off"
          spellCheck={false}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Escape" && query) {
              event.preventDefault();
              setQuery("");
            }
            if (
              event.key === "Enter" &&
              !event.nativeEvent.isComposing &&
              found[0]
            )
              on.current.jumpTo(found[0]);
          }}
          className="h-full min-w-0 flex-1 bg-transparent text-ui-13 outline-none placeholder:text-muted-foreground"
        />
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
        {found.length === 0 ? (
          <Message>{t("chatExtras.edits.noMatch")}</Message>
        ) : (
          found.map((file) => (
            <button
              key={file.path}
              type="button"
              onClick={() => on.current.jumpTo(file)}
              onMouseEnter={titleWhenCut(pathTitle(file))}
              className="flex h-[calc(28px*var(--ui-space-scale,1))] w-full cursor-pointer items-center gap-2 rounded-full px-3 text-start transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring"
            >
              <FileLabel file={file} />
            </button>
          ))
        )}
      </div>
    </aside>
  );
});

function ScopeMenu({
  scope,
  several,
  hasEdits,
  changes,
  onScope,
}: {
  scope: Scope;
  several: boolean;
  hasEdits: boolean;
  changes: ProjectChanges | undefined;
  onScope: (scope: Scope) => void;
}) {
  const t = useT();
  const options: { value: Scope; label: string; detail?: string }[] = [];
  if (hasEdits)
    options.push({ value: "chat", label: t("chatExtras.edits.allEdits") });
  if (several)
    options.push({ value: "latest", label: t("chatExtras.edits.latestReply") });
  if (changes?.repo) {
    options.push({
      value: "uncommitted",
      label: t("chatExtras.edits.uncommitted"),
    });
    if (changes.base)
      options.push({
        value: "branch",
        label: t("chatExtras.edits.branch"),
        detail: `${changes.base} → ${changes.branch ?? "HEAD"}`,
      });
    options.push({ value: "history", label: t("chatExtras.git.history") });
  }
  const label =
    scope === "branch" && changes?.base ? (
      <>
        <span className="shrink-0">{changes.base}</span>
        <HugeiconsIcon
          icon={ArrowRight02Icon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0 text-muted-foreground rtl:-scale-x-100"
        />
        <span className="min-w-0 truncate">{changes.branch ?? "HEAD"}</span>
      </>
    ) : (
      <span className="min-w-0 truncate">
        {options.find((option) => option.value === scope)?.label}
      </span>
    );
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          data-edits-scope={scope}
          title={
            scope === "chat" || scope === "latest"
              ? t("chatExtras.edits.scopeNote")
              : undefined
          }
          disabled={options.length < 2}
          className="flex h-[calc(28px*var(--ui-space-scale,1))] min-w-0 items-center gap-1.5 rounded-full px-2.5 text-ui-13 font-medium transition-colors enabled:cursor-pointer enabled:hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring data-open:bg-accent"
        >
          {label}
          {options.length > 1 ? (
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              strokeWidth={1.75}
              className="size-3.5 shrink-0 text-muted-foreground"
            />
          ) : null}
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        sideOffset={4}
        className="browser-menu library-actions-menu min-w-56 max-w-80"
      >
        {options.map((option) => (
          <DropdownMenuItem
            key={option.value}
            onSelect={() => onScope(option.value)}
          >
            <span className="flex min-w-0 flex-1 flex-col">
              <span>{option.label}</span>
              {option.detail ? (
                <span className="truncate text-xs text-muted-foreground">
                  {option.detail}
                </span>
              ) : null}
            </span>
            {option.value === scope ? (
              <HugeiconsIcon
                icon={MenuTickIcon}
                strokeWidth={2}
                className="ms-auto size-4 shrink-0"
              />
            ) : null}
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function EditsPanel() {
  const t = useT();
  const projectId = useFilesProjectId();
  const { projects } = useChatProjects();
  const edits = useChatEdits();
  const latest = useEditsStore((state) => state.latest);
  const turns = useFilesProjectTurns();
  const prefs = useDiffPrefsStore();
  const setPrefs = useDiffPrefsStore.setState;
  const [picked, setPicked] = useState<Scope | null>(null);
  const [toggled, setToggled] = useState<Record<string, boolean>>({});
  const [commit, setCommit] = useState<GitCommit | null>(null);
  const [ticked, setTicked] = useState<Record<string, boolean | undefined>>({});
  const workingFolder = projects.find(
    ({ id }) => id === projectId,
  )?.workingFolder;
  const [question, setQuestion] = useState<GitQuestion | null>(null);
  const { busy, act } = useGitAction();
  const listRef = useRef<HTMLUListElement>(null);
  const [watch] = useState(watchNear);

  const asked = useAskedChanges((state) => state.scope);
  useEffect(() => {
    if (!asked) return;
    setPicked(asked);
    useAskedChanges.setState({ scope: null });
  }, [asked]);

  const refresh = `${turns}:${edits.reduce((sum, file) => sum + file.edits.length, 0)}`;
  const wanted = (picked && folderScope(picked)) || "uncommitted";
  const folder = useFolderChanges(projectId, wanted, refresh);
  const changes = folder?.data;
  const {
    state: git,
    refused,
    refresh: gitRefresh,
  } = useGitState(projectId, refresh);
  const checkout = JSON.stringify([projectId, workingFolder, git?.branch]);
  const [tickedIn, setTickedIn] = useState(checkout);
  if (tickedIn !== checkout) {
    setTickedIn(checkout);
    setTicked({});
  }
  const place = untickedPlace(projectId, workingFolder);
  const unticked = useUnticked((all) => all[place]);
  const listed =
    folder?.scope === "uncommitted" &&
    folder.refresh === refresh &&
    gitRefresh === refresh
      ? folder.data
      : null;
  // biome-ignore lint/correctness/useExhaustiveDependencies: once for each list read
  useEffect(() => {
    if (!unticked || !git || !listed?.repo || listed.truncated) return;
    useUnticked.setState({
      [place]: stillUnticked(unticked, git, listed.changes),
    });
  }, [listed]);
  const left = unticked?.paths ?? [];
  const ticks = {
    ...ticked,
    ...Object.fromEntries(left.map((path) => [path, false])),
  };
  const tick = (paths: string[], on: boolean) => {
    if (!git) return;
    const { branch, head } = unticked ?? git;
    const others = left.filter((path) => !paths.includes(path));
    setTicked({
      ...ticked,
      ...Object.fromEntries(paths.map((path) => [path, on || undefined])),
    });
    useUnticked.setState({
      [place]: { branch, head, paths: on ? others : [...others, ...paths] },
    });
  };
  const stamps = wanted === "uncommitted" ? git?.stamps : undefined;
  const settled = wanted !== "uncommitted" || gitRefresh === refresh;
  const diffsAsked = useMemo(
    () => ({ refresh, settled, stamps }),
    [refresh, settled, stamps],
  );
  const elsewhere = useReplyElsewhere(git?.replying);
  const running = useReplyRunning() || elsewhere;

  const latestTurn = edits[0]?.edits.at(-1)?.turnId;
  const several = edits.some((file) =>
    file.edits.some((edit) => edit.turnId !== latestTurn),
  );
  const offered = (wish: Scope): boolean => {
    if (wish === "chat") return edits.length > 0;
    if (wish === "latest") return several;
    if (!changes) return true;
    return wish === "branch" && folder?.scope === "branch"
      ? Boolean(changes.base)
      : changes.repo;
  };
  const scope: Scope =
    picked && offered(picked) ? picked : offered("chat") ? "chat" : "uncommitted";
  const ofFolder = folderScope(scope) !== null;
  const loading = ofFolder && folder?.scope !== scope;

  const [keep] = useState(fileKeeper);
  const files = useMemo(() => {
    if (scope === "history") return [];
    if (ofFolder && loading) return [];
    return keep(
      ofFolder
        ? folderFiles(changes?.changes ?? [], edits)
        : editedFiles(scope === "latest" ? latest : edits),
    );
  }, [ofFolder, loading, changes, edits, scope, latest, keep]);

  const added = files.reduce((sum, file) => sum + file.added, 0);
  const removed = files.reduce((sum, file) => sum + file.removed, 0);
  const startOpen = files.length === 1 || added + removed <= OPEN_UP_TO_LINES;
  const key = (file: ChangedFile) => `${scope}:${placeOf(file)}`;
  const isOpen = (file: ChangedFile) => toggled[key(file)] ?? startOpen;
  const setAll = (open: boolean) =>
    setToggled({
      ...toggled,
      ...Object.fromEntries(files.map((file) => [key(file), open])),
    });

  const openFile = (file: ChangedFile) => {
    const opened =
      projectId && (ofFolder || !file.edited)
        ? openProjectChange(
            projectId,
            file.path,
            ofCommit(scope) ? "deleted" : file.status,
            folderScope(scope) ?? "uncommitted",
          )
        : file.edited && openEditedFile(projectId, file.edited, "changes");
    opened?.catch(() =>
      toast.error(t("browser.surfaces.editsOpenFailed", { name: file.name })),
    );
  };
  const jumpTo = (file: ChangedFile) => {
    const list = listRef.current;
    if (!list) return;
    setToggled({ ...toggled, [key(file)]: true });
    if (list.offsetParent === null) setPrefs({ fileList: false });
    holdInView(list, placeOf(file));
  };

  const committing = scope === "uncommitted" && git !== null && projectId !== null;
  const commits = committing
    ? commitChoice(git, files, ticks, Boolean(changes?.truncated))
    : null;
  const chosen = commits?.chosen ?? [];
  const isChosen = new Set(chosen);
  const secret = new Set(git?.secret);
  const large = new Set(git?.large);
  const choice: CommitChoice | null =
    commits && files.length > 0
      ? { ...commits, listed: chosen.map(({ path }) => path) }
      : null;
  const askDiscard = (only: ChangedFile | null) => {
    if (!git || !projectId) return;
    const paths = only ? pathsOf(only) : null;
    setQuestion({
      title: only
        ? t("chatExtras.git.discardTitle", { name: only.name })
        : t("chatExtras.git.discardAllTitle"),
      body: t("chatExtras.git.discardBody"),
      action: t("chatExtras.git.discard"),
      destructive: true,
      run: () =>
        void act(async () => {
          const { saved, failed } = await gitDiscard(projectId, {
            paths,
            head: git.head,
          });
          const leftOut = left.filter((path) => !paths || paths.includes(path));
          const show = failed.length ? toast.warning : toast.success;
          show(t(`chatExtras.git.${failed.length ? "discardedSome" : "discarded"}`), {
            duration: 15_000,
            description: failed.slice(0, 3).join(", ") || undefined,
            action: {
              label: t("chatExtras.git.undo"),
              onClick: () =>
                void act(async () => {
                  await gitRestore(projectId, saved);
                  // A commit made in between has forgotten them.
                  const now = useUnticked.getState()[place];
                  if (now)
                    useUnticked.setState({
                      [place]: { ...now, paths: [...new Set([...now.paths, ...leftOut])] },
                    });
                }),
            },
          });
        }),
    });
  };
  const askRemoveWorktree = () =>
    projectId &&
    setQuestion({
      title: t("chatExtras.git.removeWorktreeTitle"),
      body: t("chatExtras.git.removeWorktreeBody"),
      action: t("chatExtras.git.removeWorktree"),
      destructive: true,
      run: () =>
        void act(async () => {
          const { savedEdits } = await gitRemoveWorktree(projectId);
          toast.success(t("chatExtras.git.worktreeRemoved"));
          const renamed = Object.fromEntries(Object.entries(savedEdits).filter(([from, to]) => from !== to));
          reportMovedFiles([{ kept: [], renamed, ownFolder: false }]);
        }),
    });
  const mayDiscard = committing && !running && !busy && !git.operation && git.head;

  const actions: RowActions = {
    toggle: (file) => setToggled({ ...toggled, [key(file)]: !isOpen(file) }),
    open: openFile,
    tick: (file, next) => tick([file.path], next),
    discard: askDiscard,
    jumpTo,
  };
  const on = useRef(actions);
  useLayoutEffect(() => {
    on.current = actions;
  });

  if (edits.length === 0 && (!projectId || (changes && !changes.repo)))
    return (
      <div className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {folder?.failed ? <LoadFailed /> : t("browser.surfaces.editsEmpty")}
      </div>
    );
  const project = projects.find(({ id }) => id === projectId);
  return (
    <div className="@container flex size-full min-h-0 flex-col bg-background">
      <div className="flex h-[calc(40px*var(--ui-space-scale,1))] shrink-0 items-center gap-1 border-b border-border/70 ps-1.5 pe-1.5">
        {project && ofFolder ? (
          <span className="hidden max-w-40 shrink-0 truncate ps-2 text-ui-13 text-muted-foreground @min-[640px]:block">
            {project.name}
          </span>
        ) : null}
        {committing && files.length > 1 ? (
          <Checkbox
            data-tick-all=""
            aria-label={t("chatExtras.git.includeAll")}
            checked={chosen.length === files.length}
            onCheckedChange={(on) =>
              tick(
                files.map(({ path }) => path),
                on === true,
              )
            }
            className="ms-1.5"
          />
        ) : null}
        {ofCommit(scope) && commit ? (
          <>
            <RowAction
              icon={ArrowLeft01Icon}
              label={t("chatExtras.git.history")}
              onClick={() => setPicked("history")}
            />
            <span
              dir="auto"
              title={commit.subject}
              className="min-w-0 truncate text-ui-13 font-medium"
            >
              {commit.subject}
            </span>
          </>
        ) : (
          <ScopeMenu
            scope={scope}
            several={several}
            hasEdits={edits.length > 0}
            changes={changes}
            onScope={setPicked}
          />
        )}
        <Counts added={added} removed={removed} className="ps-1 pb-0.5" />
        <span className="min-w-0 flex-1" />
        {files.length > 1 ? (
          <RowAction
            icon={LeftToRightListBulletIcon}
            label={t("chatExtras.edits.fileList")}
            pressed={prefs.fileList}
            onClick={() => setPrefs({ fileList: !prefs.fileList })}
          />
        ) : null}
        <MoreMenu>
          <DropdownMenuItem
            disabled={files.every(isOpen)}
            onSelect={() => setAll(true)}
          >
            <MenuIcon icon={ExpandArrowsIcon} />
            {t("chatExtras.edits.expandAll")}
          </DropdownMenuItem>
          <DropdownMenuItem
            disabled={!files.some(isOpen)}
            onSelect={() => setAll(false)}
          >
            <MenuIcon icon={ContractArrowsIcon} />
            {t("chatExtras.edits.collapseAll")}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuCheckboxItem
            checked={prefs.split}
            onCheckedChange={(split) => setPrefs({ split })}
          >
            <MenuIcon icon={LayoutTwoColumnIcon} />
            {t("chatExtras.edits.sideBySide")}
          </DropdownMenuCheckboxItem>
          <DropdownMenuCheckboxItem
            checked={prefs.wrap || prefs.split}
            disabled={prefs.split}
            onCheckedChange={(wrap) => setPrefs({ wrap })}
          >
            <MenuIcon icon={LineWrapIcon} />
            {t("browser.file.wrap")}
          </DropdownMenuCheckboxItem>
          <DropdownMenuCheckboxItem
            checked={prefs.hideWhitespace}
            onCheckedChange={(hideWhitespace) => setPrefs({ hideWhitespace })}
          >
            <MenuIcon icon={ViewOffSlashIcon} />
            {t("chatExtras.edits.hideWhitespace")}
          </DropdownMenuCheckboxItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={rereadProject}>
            <MenuIcon icon={Refresh01Icon} />
            {t("browser.reload")}
          </DropdownMenuItem>
          {changes?.repo && scope !== "history" ? (
            <DropdownMenuItem onSelect={() => setPicked("history")}>
              <MenuIcon icon={Clock01Icon} />
              {t("chatExtras.git.history")}
            </DropdownMenuItem>
          ) : null}
          {mayDiscard && files.length > 0 ? (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                variant="destructive"
                onSelect={() => askDiscard(null)}
              >
                <MenuIcon icon={ArrowTurnBackwardIcon} />
                {t("chatExtras.git.discardAll")}
              </DropdownMenuItem>
            </>
          ) : null}
          {git?.worktree ? (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                variant="destructive"
                disabled={running || busy}
                onSelect={askRemoveWorktree}
              >
                <MenuIcon icon={FolderRemoveIcon} />
                {t("chatExtras.git.removeWorktree")}
              </DropdownMenuItem>
            </>
          ) : null}
        </MoreMenu>
      </div>
      {scope === "history" && projectId ? (
        <GitHistory
          projectId={projectId}
          state={git}
          refresh={refresh}
          running={running}
          onPick={(entry) => {
            setCommit(entry);
            setPicked(`commit:${entry.sha}`);
          }}
        />
      ) : files.length === 0 ? (
        <div className="flex min-h-0 flex-1 items-center justify-center p-6 text-center text-sm text-muted-foreground">
          {loading ? (
            <Spinner className="size-5" />
          ) : ofFolder && folder?.failed ? (
            <LoadFailed />
          ) : (
            t("chatExtras.edits.noChanges")
          )}
        </div>
      ) : (
        <div className="flex min-h-0 flex-1">
          <AskedContext.Provider value={diffsAsked}>
          <ul
            ref={listRef}
            className={cn(
              "min-h-0 min-w-0 flex-1 overflow-y-auto",
              prefs.fileList && files.length > 1 && "hidden @min-[640px]:block",
            )}
          >
            {files.map((file) => (
              <FileSection
                key={key(file)}
                file={file}
                open={isOpen(file)}
                ticked={committing ? isChosen.has(file) : undefined}
                left={
                  secret.has(file.path)
                    ? "secret"
                    : large.has(file.path)
                      ? "large"
                      : undefined
                }
                mayDiscard={Boolean(mayDiscard)}
                projectId={projectId}
                scope={scope}
                watch={watch}
                on={on}
              />
            ))}
            {ofFolder && changes?.truncated ? (
              <li>
                <Message>
                  {t("chatExtras.edits.firstFiles", { count: files.length })}
                </Message>
              </li>
            ) : null}
          </ul>
          </AskedContext.Provider>
          {prefs.fileList && files.length > 1 ? (
            <FileList files={files} on={on} />
          ) : null}
        </div>
      )}
      {git && projectId ? (
        <GitDock
          projectId={projectId}
          state={git}
          running={running}
          choice={choice}
          onShowChanges={
            scope === "uncommitted" ? null : () => setPicked("uncommitted")
          }
        />
      ) : null}
      {refused ? (
        <p
          data-git-refused=""
          className="shrink-0 border-t border-border/70 px-4 py-2 text-xs text-pretty text-muted-foreground"
        >
          {gitErrorText(refused, t).title}
        </p>
      ) : null}
      <GitConfirm question={question} onClose={() => setQuestion(null)} />
    </div>
  );
}
