// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { SegmentedControl } from "@/components/segmented-control";
import { Spinner } from "@/components/ui/spinner";
import { useBrowserStore } from "@/features/browser";
import { formatBytes } from "@/features/hub";
import { isImeComposing } from "@/features/settings";
import "@/i18n/en/surfaces";
import { useT } from "@/i18n";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { ContractArrowsIcon } from "@/lib/expand-icons";
import { Folder02Icon, FolderOpenIcon } from "@/lib/folder-icons";
import { toast } from "@/lib/toast";
import { titleWhenCut } from "@/lib/title-when-cut";
import { cn } from "@/lib/utils";
import {
  MoreHorizontalIcon,
  PlusSignIcon,
  Refresh01Icon,
  Search01Icon,
  ViewIcon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactElement,
  type ReactNode,
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  type ProjectChangeStatus,
  type ProjectChanges,
  type ProjectFileSearch,
  getProjectChanges,
  listProjectFiles,
  searchAllProjectFiles,
  searchProjectFiles,
} from "../api/chat-api";
import { attachProjectFile } from "../api/project-file";
import { useChatArtifactsStore } from "../artifacts/store";
import { useChatProjects } from "../hooks/use-chat-projects";
import {
  CHANGE_STATUS_LETTERS,
  type ChangeTone,
  type DirState,
  addToChatText,
  changeStatusTone,
  closeSubtree,
  dirStateAt,
  filterProjectChanges,
  flattenFileTree,
  pathsToLoad,
  splitProjectPath,
  toggleOpenPath,
} from "../utils/project-files";
import { CHAT_FILE_ICON_BUTTON, ChatFileIcon } from "./chat-file-icon";
import { RowAction } from "./edits";
import { MissingProjectFolder } from "./folder-chooser";

type Loadable<T> =
  | { status: "loading" }
  | { status: "ready"; data: T }
  | { status: "error"; message: string };

const SEARCH_DEBOUNCE_MS = 200;

const TONE_CLASS: Record<ChangeTone, string> = {
  amber: "bg-amber-500/10 text-amber-700 dark:text-amber-400",
  green: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  red: "bg-red-500/10 text-red-700 dark:text-red-400",
  neutral: "bg-muted text-muted-foreground",
};

const ROW_CLASS =
  "group relative flex min-h-menu-row min-w-0 items-center rounded-full transition-colors hover:bg-accent";

const STATUS_TEXT: Record<ChangeTone, string> = {
  amber: "text-amber-700 dark:text-amber-400",
  green: "text-emerald-700 dark:text-emerald-400",
  red: "text-red-700 dark:text-red-400",
  neutral: "text-muted-foreground",
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function RowActions({
  path,
  file,
  onCopy,
  onAdd,
}: {
  path: string;
  file: boolean;
  onCopy: (path: string) => void;
  onAdd: (path: string) => void;
}): ReactElement {
  const t = useT();
  return (
    <div className="absolute inset-y-0 end-1.5 flex items-center rounded-full bg-accent opacity-0 transition-opacity peer-focus-visible:opacity-100 focus-within:opacity-100 group-hover:opacity-100 [@media(any-pointer:coarse)]:static [@media(any-pointer:coarse)]:bg-transparent [@media(any-pointer:coarse)]:opacity-100">
      {file && (
        <RowAction
          label={t("chatComposer.quotes.addToChat")}
          icon={PlusSignIcon}
          onClick={() => onAdd(path)}
        />
      )}
      <RowAction
        label={t("linkMenu.copyPath")}
        icon={Copy01Icon}
        onClick={() => onCopy(path)}
      />
    </div>
  );
}

function StatusRow({
  depth = 0,
  children,
  tone = "muted",
}: {
  depth?: number;
  children: ReactNode;
  tone?: "muted" | "error";
}): ReactElement {
  return (
    <div
      className={cn(
        "flex items-center gap-2 py-1.5 pr-2.5 text-ui-12",
        tone === "error" ? "text-destructive" : "text-muted-foreground/80",
      )}
      style={{
        paddingLeft: `calc((${depth} * 1rem + 2.25rem) * var(--ui-space-scale, 1))`,
      }}
    >
      {children}
    </div>
  );
}

function RetryButton({ onClick }: { onClick: () => void }): ReactElement {
  const t = useT();
  return (
    <button
      type="button"
      onClick={onClick}
      className="rounded-full px-2 py-0.5 text-ui-12 font-medium text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      {t("messageActions.retry")}
    </button>
  );
}

function FileIcon({ path }: { path: string }): ReactElement {
  const { name } = splitProjectPath(path);
  return (
    <ChatFileIcon
      file={{ id: path, name, kind: "file", messageId: null, prompt: null }}
    />
  );
}

function PathLabel({ path }: { path: string }): ReactElement {
  const { dir, name } = splitProjectPath(path);
  return (
    <span className="min-w-0 flex-1 truncate">
      <span className="text-foreground">{name}</span>
      {dir && <span className="ml-2 text-muted-foreground">{dir}</span>}
    </span>
  );
}

function FileBody({
  path,
  onOpen,
  className,
  style,
  children,
}: {
  path: string;
  onOpen?: (path: string) => void;
  className: string;
  style?: CSSProperties;
  children: ReactNode;
}): ReactElement {
  if (!onOpen) {
    return (
      <div className={className} style={style}>
        {children}
      </div>
    );
  }
  return (
    <button
      type="button"
      data-project-row={path}
      onClick={() => onOpen(path)}
      onMouseEnter={titleWhenCut(path)}
      className={cn(
        className,
        "group/open peer cursor-pointer self-stretch rounded-full text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
      )}
      style={style}
    >
      {children}
    </button>
  );
}

function ChatMark({ mark }: { mark?: "A" | "M" }): ReactElement | null {
  const t = useT();
  if (!mark) return null;
  return (
    <span
      title={t(`chatExtras.edits.${mark === "A" ? "added" : "modified"}`)}
      data-changed-by-chat={mark}
      className={cn(
        "shrink-0 rounded-full px-1.5 py-0.5 text-ui-10 font-medium [@media(hover:hover)]:group-focus-visible/open:hidden [@media(hover:hover)]:group-hover:hidden",
        TONE_CLASS[mark === "A" ? "green" : "amber"],
      )}
    >
      {t(mark === "A" ? "common.new" : "chatFiles.edited")}
    </span>
  );
}

const FlatFileRow = memo(function FlatFileRow({
  path,
  status,
  mark,
  onCopy,
  onAdd,
  onOpen,
}: {
  path: string;
  status?: ProjectChangeStatus;
  mark?: "A" | "M";
  onCopy: (path: string) => void;
  onAdd: (path: string) => void;
  onOpen?: (path: string, status?: ProjectChangeStatus) => void;
}): ReactElement {
  return (
    <div className={ROW_CLASS}>
      <FileBody
        path={path}
        onOpen={onOpen && (() => onOpen(path, status))}
        className="flex min-w-0 flex-1 items-center gap-2.5 px-3 py-1.5 text-sm [@media(hover:hover)]:group-hover:pe-[calc(68px*var(--ui-space-scale,1))] [@media(hover:hover)]:focus-visible:pe-[calc(68px*var(--ui-space-scale,1))]"
      >
        {status && <ChangeStatusLabel status={status} />}
        <FileIcon path={path} />
        <PathLabel path={path} />
        {status ? null : <ChatMark mark={mark} />}
      </FileBody>
      <RowActions path={path} file={true} onCopy={onCopy} onAdd={onAdd} />
    </div>
  );
});

function ChangeStatusLabel({
  status,
}: {
  status: ProjectChangeStatus;
}): ReactElement {
  const t = useT();
  const label = t(`chatExtras.projectFiles.${status}`);
  return (
    <span
      title={label}
      className={cn(
        "w-4 shrink-0 text-center text-ui-12 font-medium",
        STATUS_TEXT[changeStatusTone(status)],
      )}
    >
      <span aria-hidden={true}>{CHANGE_STATUS_LETTERS[status]}</span>
      <span className="sr-only">{label}</span>
    </span>
  );
}

const indentOf = (depth: number) => ({
  paddingLeft: `calc((${depth} * 1rem + 0.75rem) * var(--ui-space-scale, 1))`,
});

const TreeDirRow = memo(function TreeDirRow({
  path,
  name,
  hidden,
  depth,
  open,
  loading,
  onToggle,
  onCopy,
  onAdd,
}: {
  path: string;
  name: string;
  hidden: boolean;
  depth: number;
  open: boolean;
  loading: boolean;
  onToggle: (path: string) => void;
  onCopy: (path: string) => void;
  onAdd: (path: string) => void;
}): ReactElement {
  return (
    <div className={ROW_CLASS}>
      <button
        type="button"
        data-project-row={path}
        aria-expanded={open}
        onClick={() => onToggle(path)}
        className={cn(
          "peer flex min-w-0 flex-1 self-stretch items-center gap-2.5 rounded-full py-1.5 pe-3 [@media(hover:hover)]:group-hover:pe-[calc(68px*var(--ui-space-scale,1))] [@media(hover:hover)]:focus-visible:pe-[calc(68px*var(--ui-space-scale,1))] text-left text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
          hidden && "text-muted-foreground",
        )}
        style={indentOf(depth)}
      >
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          className={cn(
            "size-3.5 shrink-0 text-muted-foreground/70 transition-transform",
            open && "rotate-90",
          )}
        />
        <HugeiconsIcon
          icon={open ? FolderOpenIcon : Folder02Icon}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        <span className="min-w-0 flex-1 truncate">{name}</span>
        {loading && <Spinner className="size-3 text-muted-foreground" />}
      </button>
      <RowActions
        path={path}
        file={false}
        onCopy={onCopy}
        onAdd={onAdd}
      />
    </div>
  );
});

const TreeFileRow = memo(function TreeFileRow({
  path,
  name,
  size,
  hidden,
  depth,
  mark,
  onCopy,
  onAdd,
  onOpen,
}: {
  path: string;
  name: string;
  size?: number | null;
  hidden: boolean;
  depth: number;
  mark?: "A" | "M";
  onCopy: (path: string) => void;
  onAdd: (path: string) => void;
  onOpen?: (path: string) => void;
}): ReactElement {
  return (
    <div className={ROW_CLASS}>
      <FileBody
        path={path}
        onOpen={onOpen}
        className={cn(
          "flex min-w-0 flex-1 items-center gap-2.5 py-1.5 pe-3 text-sm [@media(hover:hover)]:group-hover:pe-[calc(68px*var(--ui-space-scale,1))] [@media(hover:hover)]:focus-visible:pe-[calc(68px*var(--ui-space-scale,1))]",
          hidden && "text-muted-foreground",
        )}
        style={indentOf(depth)}
      >
        <span className="size-3.5 shrink-0" />
        <FileIcon path={path} />
        <span className="min-w-0 flex-1 truncate">{name}</span>
        <ChatMark mark={mark} />
        <span className="shrink-0 text-xs tabular-nums text-muted-foreground [@media(hover:hover)]:group-focus-visible/open:hidden [@media(hover:hover)]:group-hover:hidden">
          {size == null ? "" : formatBytes(size)}
        </span>
      </FileBody>
      <RowActions
        path={path}
        file={true}
        onCopy={onCopy}
        onAdd={onAdd}
      />
    </div>
  );
});

type PanelProps = {
  projectId: string;
  className?: string;
  changedByChat?: ReadonlyMap<string, "A" | "M">;
  refreshKey?: number | string;
  onOpenFile?: (path: string) => void;
  onOpenChange?: (path: string, status: ProjectChangeStatus) => void;
};

export function ProjectFilesPanel(props: PanelProps): ReactElement {
  const { projects } = useChatProjects();
  const project = projects.find(({ id }) => id === props.projectId);
  const { workingFolder, workingFolderStatus } = project ?? {};
  if (project && workingFolder && (workingFolderStatus ?? "ok") !== "ok")
    return <MissingProjectFolder project={project} />;
  return (
    <ProjectFiles
      key={`${props.projectId}|${workingFolder ?? ""}`}
      {...props}
    />
  );
}

const ROW = "[data-project-row]";

function rowsIn(list: HTMLElement | null): HTMLElement[] {
  return Array.from(list?.querySelectorAll<HTMLElement>(ROW) ?? []);
}

function ProjectFiles({
  projectId,
  className,
  changedByChat,
  refreshKey = 0,
  onOpenFile,
  onOpenChange,
}: PanelProps): ReactElement {
  const t = useT();
  const [dirs, setDirs] = useState<Record<string, DirState>>({});
  const [open, setOpen] = useState<Set<string>>(() => new Set());
  const [mode, setMode] = useState<"all" | "changes">("all");
  const [changes, setChanges] = useState<Loadable<ProjectChanges>>({
    status: "loading",
  });
  const [query, setQuery] = useState("");
  const [search, setSearch] = useState<Loadable<ProjectFileSearch> | null>(
    null,
  );
  const [foundFor, setFoundFor] = useState("");
  const [searchNonce, setSearchNonce] = useState(0);
  const [showHidden, setShowHidden] = useState(false);
  const dirControllers = useRef(new Map<string, AbortController>());
  const changesController = useRef<AbortController | null>(null);

  const loadDir = useCallback(
    (path: string) => {
      dirControllers.current.get(path)?.abort();
      const controller = new AbortController();
      dirControllers.current.set(path, controller);
      setDirs((prev) =>
        dirStateAt(prev, path)?.status === "ready"
          ? prev
          : { ...prev, [path]: { status: "loading" } },
      );
      listProjectFiles(projectId, path, showHidden, controller.signal)
        .then(
          (listing) => {
            if (controller.signal.aborted) return;
            setDirs((prev) => ({
              ...prev,
              [path]: { status: "ready", listing },
            }));
          },
          (error) => {
            if (controller.signal.aborted) return;
            setDirs((prev) => ({
              ...prev,
              [path]: { status: "error", message: errorMessage(error) },
            }));
          },
        )
        .finally(() => {
          if (dirControllers.current.get(path) === controller) {
            dirControllers.current.delete(path);
          }
        });
    },
    [projectId, showHidden],
  );

  const loadChanges = useCallback(() => {
    changesController.current?.abort();
    const controller = new AbortController();
    changesController.current = controller;
    setChanges((prev) =>
      prev.status === "ready" ? prev : { status: "loading" },
    );
    getProjectChanges(projectId, controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) setChanges({ status: "ready", data });
      },
      (error) => {
        if (controller.signal.aborted) return;
        setChanges((prev) =>
          prev.status === "ready"
            ? prev
            : { status: "error", message: errorMessage(error) },
        );
      },
    );
  }, [projectId]);

  useEffect(() => {
    for (const path of pathsToLoad(dirs, open)) loadDir(path);
  }, [dirs, open, loadDir]);

  useEffect(() => {
    loadChanges();
  }, [loadChanges]);

  useEffect(() => {
    const controllers = dirControllers.current;
    return () => {
      for (const controller of controllers.values()) controller.abort();
      controllers.clear();
      changesController.current?.abort();
    };
  }, []);

  const repo = changes.status === "ready" && changes.data.repo;
  const changeCount = repo ? changes.data.changes.length : 0;
  const view = repo && mode === "changes" ? "changes" : "all";

  const trimmed = query.trim();
  const folderQuery = view === "all" ? trimmed : "";
  // biome-ignore lint/correctness/useExhaustiveDependencies: searchNonce is the refetch trigger for Refresh and Retry.
  useEffect(() => {
    if (!folderQuery) {
      setSearch(null);
      return;
    }
    const controller = new AbortController();
    setSearch((prev) =>
      prev?.status === "ready" ? prev : { status: "loading" },
    );
    const timer = window.setTimeout(() => {
      const find = showHidden ? searchAllProjectFiles : searchProjectFiles;
      find(projectId, folderQuery, controller.signal).then(
        (data) => {
          if (controller.signal.aborted) return;
          setSearch({ status: "ready", data });
          setFoundFor(folderQuery);
        },
        (error) => {
          if (!controller.signal.aborted) {
            setSearch({ status: "error", message: errorMessage(error) });
          }
        },
      );
    }, SEARCH_DEBOUNCE_MS);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [projectId, folderQuery, searchNonce, showHidden]);

  const refresh = useCallback(() => {
    for (const controller of dirControllers.current.values()) {
      controller.abort();
    }
    dirControllers.current.clear();
    const shown = ["", ...open];
    setDirs((prev) =>
      Object.fromEntries(
        shown.flatMap((path) => {
          const state = dirStateAt(prev, path);
          return state ? [[path, state]] : [];
        }),
      ),
    );
    for (const path of shown) loadDir(path);
    loadChanges();
    setSearchNonce((n) => n + 1);
  }, [loadChanges, loadDir, open]);

  const refreshRef = useRef(refresh);
  refreshRef.current = refresh;
  const refreshedFor = useRef(`${refreshKey}:${showHidden}`);
  useEffect(() => {
    const next = `${refreshKey}:${showHidden}`;
    if (refreshedFor.current === next) return;
    refreshedFor.current = next;
    refreshRef.current();
  }, [refreshKey, showHidden]);

  const toggleDir = useCallback((path: string) => {
    setOpen((prev) =>
      prev.has(path) ? closeSubtree(prev, path) : toggleOpenPath(prev, path),
    );
  }, []);

  const copyPath = useCallback(
    (path: string) => {
      void copyToClipboard(path).then((copied) => {
        if (copied) toast.success(t("linkMenu.pathCopied"));
        else toast.error(t("linkMenu.copyFailed"));
      });
    },
    [t],
  );

  const addToChat = useCallback(
    async (path: string) => {
      const { attachToChat, chat } = useBrowserStore.getState();
      try {
        if (!attachToChat) useChatArtifactsStore.getState().stageFixPrompt(addToChatText(path));
        else {
          const attach = async (file: File) => (useBrowserStore.getState().chat === chat ? attachToChat(file) : undefined);
          if (!(await attachProjectFile(chat, projectId, path, attach))) return;
        }
        toast.success(t("chatExtras.projectFiles.addedToMessage"));
      } catch (error) {
        toast.error(errorMessage(error));
      }
    },
    [projectId, t],
  );

  const opens = useRef({ onOpenFile, onOpenChange });
  useLayoutEffect(() => {
    opens.current = { onOpenFile, onOpenChange };
  });
  const openFile = useCallback((path: string) => opens.current.onOpenFile?.(path), []);
  const openChange = useCallback((path: string, status?: ProjectChangeStatus) => {
    const { onOpenChange: change, onOpenFile: file } = opens.current;
    if (change && status) change(path, status);
    else file?.(path);
  }, []);

  const list = useRef<HTMLDivElement>(null);
  const searchBox = useRef<HTMLInputElement>(null);
  const navigateRows = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const items = rowsIn(list.current);
    const row = (event.target as HTMLElement).closest<HTMLElement>(ROW);
    const at = row ? items.indexOf(row) : -1;
    if (!row || at < 0 || event.altKey || event.ctrlKey || event.metaKey)
      return;
    const expanded = row.getAttribute("aria-expanded");
    const path = row.dataset.projectRow ?? "";
    let next: HTMLElement | null | undefined;
    if (event.key === "ArrowDown") next = items[at + 1];
    else if (event.key === "ArrowUp") next = items[at - 1] ?? searchBox.current;
    else if (event.key === "Home") next = items[0];
    else if (event.key === "End") next = items.at(-1);
    else if (event.key === "ArrowRight" && expanded) {
      if (expanded === "false") toggleDir(path);
      else if (items[at + 1]?.dataset.projectRow?.startsWith(`${path}/`))
        next = items[at + 1];
    } else if (event.key === "ArrowLeft") {
      if (expanded === "true") toggleDir(path);
      else {
        const { dir } = splitProjectPath(path);
        next = items.find((item) => item.dataset.projectRow === dir);
      }
    } else return;
    event.preventDefault();
    next?.focus();
  };

  const rows = useMemo(() => flattenFileTree(dirs, open), [dirs, open]);
  const rootState = dirs[""];
  const rootListing = rootState?.status === "ready" ? rootState.listing : null;
  let body: ReactNode;
  if (folderQuery) {
    if (!search || search.status === "loading") {
      body = (
        <StatusRow>
          <Spinner className="size-3" />
          {t("chatExtras.projectFiles.searching")}
        </StatusRow>
      );
    } else if (search.status === "error") {
      body = (
        <StatusRow tone="error">
          {search.message}
          <RetryButton onClick={() => setSearchNonce((n) => n + 1)} />
        </StatusRow>
      );
    } else {
      body = (
        <>
          {search.data.results.length === 0 ? (
            <StatusRow>{t("chatExtras.edits.noMatch")}</StatusRow>
          ) : (
            search.data.results.map((result) => (
              <FlatFileRow
                key={result.path}
                path={result.path}
                mark={changedByChat?.get(result.path)}
                onCopy={copyPath}
                onAdd={addToChat}
                onOpen={onOpenFile && openFile}
              />
            ))
          )}
          {search.data.truncated && (
            <StatusRow>{t("chatExtras.projectFiles.partlySearched")}</StatusRow>
          )}
        </>
      );
    }
  } else if (view === "changes" && changes.status === "ready") {
    const list = filterProjectChanges(changes.data.changes, trimmed);
    body = (
      <>
        {list.length === 0 ? (
          <StatusRow>
            {t(trimmed ? "chatExtras.edits.noMatch" : "chatExtras.edits.noChanges")}
          </StatusRow>
        ) : (
          list.map((change) => (
            <FlatFileRow
              key={`${change.status}:${change.path}`}
              path={change.path}
              status={change.status}
              onCopy={copyPath}
              onAdd={addToChat}
              onOpen={
                onOpenChange || (change.status !== "deleted" && onOpenFile)
                  ? openChange
                  : undefined
              }
            />
          ))
        )}
        {changes.data.truncated && (
          <StatusRow>
            {t("chatExtras.projectFiles.firstChanges", { count: changeCount })}
          </StatusRow>
        )}
      </>
    );
  } else {
    body = rows.map((row) => {
      const key = `${row.type}:${row.path}`;
      if (row.type === "loading") {
        return row.depth === 0 ? (
          <StatusRow key={key}>
            <Spinner className="size-3" />
            {t("shell.search.loading")}
          </StatusRow>
        ) : null;
      }
      if (row.type === "empty") {
        return (
          <StatusRow key={key} depth={row.depth}>
            {t("chatExtras.projectFiles.empty")}
          </StatusRow>
        );
      }
      if (row.type === "truncated") {
        return (
          <StatusRow key={key} depth={row.depth}>
            {t("chatExtras.projectFiles.firstItems", { count: row.count })}
          </StatusRow>
        );
      }
      if (row.type === "error") {
        return (
          <StatusRow key={key} depth={row.depth} tone="error">
            {row.message}
            <RetryButton onClick={() => loadDir(row.path)} />
          </StatusRow>
        );
      }
      const { entry, path, depth } = row;
      return entry.kind === "dir" ? (
        <TreeDirRow
          key={key}
          path={path}
          name={entry.name}
          hidden={entry.hidden}
          depth={depth}
          open={row.open}
          loading={row.open && dirStateAt(dirs, path)?.status === "loading"}
          onToggle={toggleDir}
          onCopy={copyPath}
          onAdd={addToChat}
        />
      ) : (
        <TreeFileRow
          key={key}
          path={path}
          name={entry.name}
          size={entry.size}
          hidden={entry.hidden}
          depth={depth}
          mark={changedByChat?.get(path)}
          onCopy={copyPath}
          onAdd={addToChat}
          onOpen={onOpenFile && openFile}
        />
      );
    });
  }

  return (
    <div className={cn("mt-8 rounded-2xl bg-muted px-4 py-4 dark:bg-muted/30", className)}>
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex h-[calc(32px*var(--ui-space-scale,1))] min-w-0 flex-1 basis-36 items-center gap-2 rounded-full bg-wash-5 ps-3 pe-2 dark:bg-muted">
          <HugeiconsIcon
            icon={Search01Icon}
            strokeWidth={1.75}
            className="size-4 shrink-0 text-muted-foreground"
          />
          <input
            ref={searchBox}
            type="text"
            aria-label={t("chatExtras.projectFiles.search")}
            placeholder={t("chatExtras.projectFiles.search")}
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
              if (isImeComposing(event.nativeEvent)) return;
              const [first] = rowsIn(list.current);
              if (event.key === "ArrowDown") {
                event.preventDefault();
                first?.focus();
              }
              if (
                event.key === "Enter" &&
                trimmed &&
                (view === "changes" || foundFor === trimmed)
              ) {
                first?.click();
              }
            }}
            className="h-full min-w-0 flex-1 bg-transparent text-ui-14 outline-none placeholder:text-muted-foreground"
          />
        </div>
        {repo && (
          <SegmentedControl
            value={view}
            options={[
              { value: "all", label: t("chatExtras.projectFiles.all") },
              {
                value: "changes",
                label: (
                  <span className="flex items-center gap-1.5">
                    {t("browser.file.changes")}
                    {changeCount > 0 && (
                      <span className="rounded-full bg-wash-10 px-1.5 text-ui-11 tabular-nums">
                        {changes.status === "ready" && changes.data.truncated
                          ? `${changeCount}+`
                          : changeCount}
                      </span>
                    )}
                  </span>
                ),
              },
            ]}
            onValueChange={setMode}
            ariaLabel={t("chatExtras.projectFiles.shown")}
            size="compact"
            className="w-auto shrink-0 [&>label]:flex-auto"
          />
        )}
        <DropdownMenu>
          <DropdownMenuTrigger asChild={true}>
            <button
              type="button"
              aria-label={t("browser.more")}
              className={CHAT_FILE_ICON_BUTTON}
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
            className="browser-menu library-actions-menu w-52"
          >
            <DropdownMenuItem onSelect={refresh}>
              <HugeiconsIcon
                icon={Refresh01Icon}
                strokeWidth={1.75}
                className="size-icon"
              />
              {t("messageActions.refresh")}
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={() => setShowHidden(!showHidden)}>
              <HugeiconsIcon
                icon={showHidden ? ViewOffSlashIcon : ViewIcon}
                strokeWidth={1.75}
                className="size-icon"
              />
              {t(
                showHidden
                  ? "chatExtras.projectFiles.hideHidden"
                  : "chatExtras.projectFiles.showHidden",
              )}
            </DropdownMenuItem>
            <DropdownMenuItem
              disabled={open.size === 0}
              onSelect={() => setOpen(new Set())}
            >
              <HugeiconsIcon
                icon={ContractArrowsIcon}
                strokeWidth={1.75}
                className="size-icon"
              />
              {t("chatExtras.edits.collapseAll")}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
      {rootListing && (
        <p
          className="mt-3 truncate px-3 text-ui-12 text-muted-foreground"
          title={rootListing.root}
        >
          {rootListing.root.split(/[\\/]/).filter(Boolean).pop() ??
            rootListing.root}
          {!rootListing.chosen && (
            <span className="text-muted-foreground/70">
              {" "}
              · {t("projectDialog.workingFolder.managedFolder")}
            </span>
          )}
          {repo && changes.data.branch ? (
            <span> · {changes.data.branch}</span>
          ) : null}
        </p>
      )}
      <div ref={list} onKeyDown={navigateRows} className="mt-2 flex flex-col">
        {body}
      </div>
    </div>
  );
}
