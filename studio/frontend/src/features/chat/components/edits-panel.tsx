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
import { Spinner } from "@/components/ui/spinner";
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
  ArrowRight02Icon,
  ArrowUpRight01Icon,
  BubbleChatIcon,
  LayoutTwoColumnIcon,
  LeftToRightListBulletIcon,
  MoreHorizontalIcon,
  Refresh01Icon,
  Search01Icon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  type ProjectChangeScope,
  type ProjectChangeStatus,
  type ProjectChanges,
  type ProjectFileDiff,
  getProjectChanges,
  getProjectFileDiff,
} from "../api/chat-api";
import { useChatProjects } from "../hooks/use-chat-projects";
import {
  type EditedFile,
  editsOfMessage,
  unifiedDiff,
} from "../lib/chat-edits";
import { useChatEdits, useEditsStore } from "../stores/chat-edits-store";
import { useDiffPrefsStore } from "../stores/diff-prefs-store";
import { splitProjectPath } from "../utils/project-files";
import { CHAT_FILE_ICON_BUTTON, ChatFileIcon } from "./chat-file-icon";
import {
  openEditedFile,
  openProjectChange,
  readEditedFile,
  useFilesProjectId,
  useFilesProjectTurns,
} from "./chat-files-menu";
import { Counts, RowAction } from "./edits";

const MAX_INLINE_LINES = 400;
const MAX_SOURCE_BYTES = 1024 * 1024;
const OPEN_UP_TO_LINES = 300;
const ROW_PX = 19;

type ChatScope = "chat" | "latest";
type Scope = ChatScope | ProjectChangeScope;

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

function editedFiles(edits: readonly EditedFile[]): ChangedFile[] {
  return edits.map((file) => ({
    path: file.path,
    name: file.name,
    dir: file.dir,
    status: file.created ? "added" : "modified",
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
    edited: edits.find((file) => file.path === path),
  }));
}

function useFolderChanges(
  projectId: string | null,
  scope: ProjectChangeScope,
  refresh: string,
) {
  const [state, setState] = useState<{
    projectId: string;
    scope: ProjectChangeScope;
    data: ProjectChanges;
  } | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh only asks again
  useEffect(() => {
    if (!projectId) return;
    const controller = new AbortController();
    getProjectChanges(projectId, controller.signal, scope).then(
      (data) => setState({ projectId, scope, data }),
      () => {
        if (controller.signal.aborted) return;
        const data = {
          repo: false,
          branch: null,
          changes: [],
          truncated: false,
        };
        setState((last) =>
          last?.projectId === projectId && last.scope === scope
            ? last
            : { projectId, scope, data },
        );
      },
    );
    return () => controller.abort();
  }, [projectId, scope, refresh]);
  return state?.projectId === projectId ? state : null;
}

/** Mounts what it holds once it is near the view, so opening every file stays quick. */
function WhenNear({
  height,
  children,
}: { height: number; children: () => ReactNode }) {
  const [near, setNear] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (near || !ref.current) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) setNear(true);
      },
      { rootMargin: "600px" },
    );
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, [near]);
  return near ? children() : <div ref={ref} style={{ height }} />;
}

const HOLD_MS = 1200;

/** Scrolls to a file and stays there while the diffs around it load, until the reader scrolls. */
function holdInView(list: HTMLElement, path: string): void {
  const until = performance.now() + HOLD_MS;
  const stop = new AbortController();
  const step = () => {
    if (stop.signal.aborted) return;
    const row = list.querySelector(`[data-edits-file="${CSS.escape(path)}"]`);
    if (!row || performance.now() > until) return stop.abort();
    const off =
      row.getBoundingClientRect().top - list.getBoundingClientRect().top;
    if (Math.abs(off) > 1) list.scrollTop += off;
    requestAnimationFrame(step);
  };
  // A frame later: the Enter that picked the file is still on its way up.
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

function FileDiff({
  projectId,
  file,
  scope,
  refresh,
  onOpen,
}: {
  projectId: string | null;
  file: ChangedFile;
  scope: Scope;
  refresh: string;
  onOpen: () => void;
}) {
  const t = useT();
  const { split, wrap, hideWhitespace } = useDiffPrefsStore();
  const [fetched, setFetched] = useState<ProjectFileDiff | "failed" | null>(
    null,
  );
  const [again, setAgain] = useState(0);
  const { path, diff: known } = file;
  const folder = scope === "branch" || scope === "uncommitted" ? scope : null;
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh and again only ask again
  useEffect(() => {
    if (!folder || !projectId) return;
    const controller = new AbortController();
    getProjectFileDiff(projectId, path, folder, controller.signal).then(
      setFetched,
      () => {
        if (!controller.signal.aborted) setFetched("failed");
      },
    );
    return () => controller.abort();
  }, [projectId, path, folder, refresh, again]);
  const diff =
    known ?? (fetched && fetched !== "failed" ? fetched.diff : undefined);

  const [source, setSource] = useState<{ of: string; text: string } | null>(
    null,
  );
  const readSource = () => {
    if (diff === undefined) return;
    readEditedFile(projectId, useEditsStore.getState().session, path)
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
                : "chatExtras.edits.noChanges",
            )}
      </Message>
    );
  return (
    <div data-edits-diff="">
      <div className="overflow-x-auto">
        <DiffView
          diff={diff}
          name={file.name}
          source={source?.of === diff ? source.text : undefined}
          onSource={file.status === "deleted" ? undefined : readSource}
          maxRows={MAX_INLINE_LINES}
          onMore={onOpen}
          wrap={wrap}
          split={split}
          hideWhitespace={hideWhitespace}
          className="py-0"
        />
      </div>
    </div>
  );
}

const pathTitle = ({ path, oldPath }: ChangedFile) =>
  oldPath ? `${oldPath} → ${path}` : path;

const STATUS_LETTER: Partial<Record<ProjectChangeStatus, string>> = {
  added: "A",
  untracked: "A",
  deleted: "D",
  renamed: "R",
};

function FileLabel({ file }: { file: ChangedFile }) {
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
      <span className="flex shrink-0 items-center gap-1 pb-px text-xs">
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

function MenuIcon({ icon }: { icon: IconSvgElement }) {
  return <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />;
}

function MoreMenu({
  children,
  className,
}: { children: ReactNode; className?: string }) {
  const t = useT();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          aria-label={t("browser.more")}
          className={cn(CHAT_FILE_ICON_BUTTON, className)}
        >
          <HugeiconsIcon
            icon={MoreHorizontalIcon}
            strokeWidth={1.75}
            className="size-4"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        sideOffset={4}
        className="browser-menu library-actions-menu w-56"
      >
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function FileSection({
  file,
  open,
  onToggle,
  onOpen,
  children,
}: {
  file: ChangedFile;
  open: boolean;
  onToggle: () => void;
  onOpen: () => void;
  children: ReactNode;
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
    <li data-edits-file={file.path}>
      <div className="edits-row sticky top-0 z-10 flex h-[calc(30px*var(--ui-space-scale,1))] items-center pe-1.5">
        <button
          type="button"
          aria-expanded={open}
          onClick={onToggle}
          onMouseEnter={titleWhenCut(pathTitle(file))}
          className="flex h-full min-w-0 flex-1 cursor-pointer items-center gap-2 ps-3 pe-1.5 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none"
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
          onClick={onOpen}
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
        </MoreMenu>
      </div>
      {open ? children : null}
    </li>
  );
}

function FileList({
  files,
  onPick,
}: { files: readonly ChangedFile[]; onPick: (file: ChangedFile) => void }) {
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
              onPick(found[0]);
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
              onClick={() => onPick(file)}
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
}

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
              ? t("chatExtras.edits.note")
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
  const turns = useFilesProjectTurns();
  const prefs = useDiffPrefsStore();
  const setPrefs = useDiffPrefsStore.setState;
  const [reloads, setReloads] = useState(0);
  const [picked, setPicked] = useState<Scope | null>(null);
  const [toggled, setToggled] = useState<Record<string, boolean>>({});
  const listRef = useRef<HTMLUListElement>(null);

  const refresh = `${reloads}:${turns}:${edits.reduce((sum, file) => sum + file.edits.length, 0)}`;
  const wanted = picked === "branch" ? "branch" : "uncommitted";
  const folder = useFolderChanges(projectId, wanted, refresh);
  const changes = folder?.data;

  const latest = edits[0]?.edits.at(-1)?.messageId;
  const several = edits.some((file) =>
    file.edits.some((edit) => edit.messageId !== latest),
  );
  const offered: Record<Scope, boolean> = {
    chat: edits.length > 0,
    latest: several,
    uncommitted: changes ? changes.repo : picked === "uncommitted",
    branch: changes ? Boolean(changes.base) : picked === "branch",
  };
  const scope: Scope =
    picked && offered[picked] ? picked : offered.chat ? "chat" : "uncommitted";
  const ofFolder = scope === "uncommitted" || scope === "branch";
  const loading = ofFolder && folder?.scope !== scope;

  const files = useMemo(() => {
    if (ofFolder)
      return loading ? [] : folderFiles(changes?.changes ?? [], edits);
    return editedFiles(
      scope === "latest" && latest ? editsOfMessage(edits, latest) : edits,
    );
  }, [ofFolder, loading, changes, edits, scope, latest]);

  const added = files.reduce((sum, file) => sum + file.added, 0);
  const removed = files.reduce((sum, file) => sum + file.removed, 0);
  const startOpen = files.length === 1 || added + removed <= OPEN_UP_TO_LINES;
  const key = (file: ChangedFile) => `${scope}:${file.path}`;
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
            file.status,
            scope === "branch" ? "branch" : "uncommitted",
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
    holdInView(list, file.path);
  };

  if (edits.length === 0 && (!projectId || (changes && !changes.repo)))
    return (
      <div className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {t("browser.surfaces.editsEmpty")}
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
        <ScopeMenu
          scope={scope}
          several={several}
          hasEdits={edits.length > 0}
          changes={changes}
          onScope={setPicked}
        />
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
          <DropdownMenuItem onSelect={() => setReloads(reloads + 1)}>
            <MenuIcon icon={Refresh01Icon} />
            {t("browser.reload")}
          </DropdownMenuItem>
        </MoreMenu>
      </div>
      {files.length === 0 ? (
        <div className="flex min-h-0 flex-1 items-center justify-center p-6 text-center text-sm text-muted-foreground">
          {loading ? (
            <Spinner className="size-5" />
          ) : (
            t("chatExtras.edits.noChanges")
          )}
        </div>
      ) : (
        <div className="flex min-h-0 flex-1">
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
                onToggle={() =>
                  setToggled({ ...toggled, [key(file)]: !isOpen(file) })
                }
                onOpen={() => openFile(file)}
              >
                <WhenNear
                  height={
                    Math.min(file.added + file.removed + 6, MAX_INLINE_LINES) *
                    ROW_PX
                  }
                >
                  {() => (
                    <FileDiff
                      projectId={projectId}
                      file={file}
                      scope={scope}
                      refresh={refresh}
                      onOpen={() => openFile(file)}
                    />
                  )}
                </WhenNear>
              </FileSection>
            ))}
            {ofFolder && changes?.truncated ? (
              <li>
                <Message>
                  {t("chatExtras.edits.firstFiles", { count: files.length })}
                </Message>
              </li>
            ) : null}
          </ul>
          {prefs.fileList && files.length > 1 ? (
            <FileList files={files} onPick={jumpTo} />
          ) : null}
        </div>
      )}
    </div>
  );
}
