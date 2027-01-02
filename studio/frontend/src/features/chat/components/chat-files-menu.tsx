// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  listSandboxFiles,
  saveSandboxFile,
} from "@/components/assistant-ui/sandbox-download";
import {
  folderSession,
  sandboxFilePath,
  sandboxSessionIdFor,
} from "@/components/assistant-ui/sandbox-files";
import { sandboxUploadListeners } from "@/components/assistant-ui/sandbox-upload";
import {
  type JumpToMessage,
  requestJumpToMessage,
} from "@/components/assistant-ui/message-jump";
import { findChatOutputTarget } from "@/components/assistant-ui/chat-output-target";
import { findChatSnippetTarget } from "@/components/assistant-ui/chat-snippet-target";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { ListScrollbar } from "@/components/assistant-ui/composer-model-picker/list-scrollbar";
import { looksLikeText } from "@/components/file-viewer";
import { engineFindsSkippedContent } from "@/components/assistant-ui/math-block-containment";
import { loadSandboxFile } from "@/components/assistant-ui/sandbox-file-load";
import { useSandboxImage } from "@/components/assistant-ui/use-sandbox-image";
import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { isTouchClick } from "@/components/ui/touch-click";

import {
  canShowFile,
  type FileViewMode,
  borrowedNewerFile,
  filesOpenInPanel,
  openFileInBrowser,
  openHtmlInBrowser,
  panelViewsAvailable,
  rereadFileWith,
  useBrowserStore,
} from "@/features/browser";
import { isImeComposing, useShortcut } from "@/features/settings";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import {
  SortRadio,
  fileKind,
  formatSize,
} from "@/features/library";
import { useBuilt } from "@/lib/build-later";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { type TranslationKey, translate, useLocale, useT } from "@/i18n";
import {
  downloadFile,
  downloadUrl,
  isDownloadCancelled,
} from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { useAui, useAuiState } from "@assistant-ui/react";
import {
  Cancel01Icon,
  Download01Icon,
  FilterMailIcon,
  LayoutAlignRightIcon,
  ListIcon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import {
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type RefObject,
  Suspense,
  createContext,
  lazy,
  memo,
  use,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { create } from "zustand";
import {
  type ProjectChangeScope,
  type ProjectChangeStatus,
  type ProjectFileDiff,
  getProjectFileDiff,
  readProjectFile,
} from "../api/chat-api";
import { useChatProjectScope } from "../chat-project-scope";
import { type EditedFile, stillChanged, unifiedDiff } from "../lib/chat-edits";
import { useChatEdits, useEditsStore } from "../stores/chat-edits-store";
import { projectFolder, useChatProjects } from "../hooks/use-chat-projects";
import {
  type ChatFile,
  type ChatFileSort,
  type ChatFolder,
  arrangeChatFiles,
  chatFileBytes,
  filesNamedElsewhere,
  scheduleChatFiles,
  settledMessageCount,
  withoutMovedCopies,
} from "../lib/chat-files";
import { MAX_CHAT_IMAGE_BYTES } from "../image-normalize";
import { decodeHtmlAttachmentBytes } from "../attachment-content";
import { chatFilePreviewSource } from "../lib/chat-file-preview-source";
import { summaryOutputs, withNetEdits, withoutFolderFiles } from "../lib/chat-summary";
import { matchRanges } from "../lib/match-ranges";
import {
  showActivitySidebar,
  useActivitySidebar,
  useActivitySidebarFits,
  useActivitySidebarShown,
} from "../stores/activity-sidebar-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { rereadProject, useFilesProject } from "../stores/files-project-store";
import { useSideChatFileSessions } from "../stores/side-chat-files";
import { userPromptPreview } from "../utils/rewind";
import {
  CHAT_FILE_ICON_BUTTON,
  ChatFileIcon,
} from "./chat-file-icon";
import { CHAT_MENU_TRIGGER } from "./chat-header-menu";
import { ChooseFolder, useCanAddFolder } from "./folder-chooser";
import {
  ChatSummaryPage,
  SUMMARY_ICON,
  SUMMARY_PREVIEW_ROWS,
  SummaryRow,
  SummaryViewAll,
  useChatHasMessages,
} from "./chat-summary";
import { useChatTasks } from "./task-controls";

const useChatFiles = create<{ files: ChatFile[] }>(() => ({ files: [] }));

const NO_FOLDERS: ChatFolder[] = [];


export function ChatFilesBridge() {
  const settled = useAuiState(({ thread }) =>
    thread.isRunning ? null : thread.messages,
  );
  // Changes per turn, not per token: a chat opened mid-stream still lists its earlier files.
  const settledCount = useAuiState(({ thread }) => settledMessageCount(thread));
  const aui = useAui();
  const running = useAuiState(({ thread }) => thread.isRunning);
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);
  const projectId = useChatProjectScope();
  const threadId = remoteId ?? activeThreadId ?? undefined;
  const { projects } = useChatProjects();
  const project = projects.find(({ id }) => id === projectId);
  const ownFolder = Boolean(project?.workingFolder);
  const edits = useChatEdits();
  const chatSession = sandboxSessionIdFor(threadId, projectId);
  const sessionNow = chatSession && folderSession({ sessionId: chatSession, folder: project?.folder });
  const unmarkedFolder = project?.unmarkedFolder;
  const [found, setFound] = useState<ChatFile[]>([]);
  const sideSessions = useSideChatFileSessions();
  const sessionKey = [
    ...new Set([sessionNow, threadId, ...sideSessions]),
  ]
    .filter((id): id is string => Boolean(id))
    .join("\u0000");
  // Projects the chat has left, listed only to recognise the copies it took along.
  const leftKey = JSON.stringify(filesNamedElsewhere(found, sessionKey.split("\u0000")));
  const [listed, setListed] = useState<{
    key: string;
    folders: ChatFolder[];
  } | null>(null);
  const [uploads, setUploads] = useState(0);
  const listedKey = useRef<string | null>(null);

  useEffect(() => {
    const sessions = sessionKey.split("\u0000");
    const listener = (uploaded: string) => {
      if (uploaded === chatSession || sessions.includes(uploaded)) {
        setUploads((count) => count + 1);
      }
    };
    sandboxUploadListeners.add(listener);
    return () => {
      sandboxUploadListeners.delete(listener);
    };
  }, [sessionKey, chatSession]);

  // Tools write to the folder without always naming the file.
  // biome-ignore lint/correctness/useExhaustiveDependencies: uploads and side chat saves only trigger a re-list.
  useEffect(() => {
    if (!sessionKey || (running && listedKey.current === sessionKey)) {
      return;
    }
    let live = true;
    const sessions = sessionKey.split("\u0000");
    const named: string[] = JSON.parse(leftKey);
    const left = [...new Set(named.map((file) => file.split("\u0000")[0]))];
    Promise.all(
      [...sessions, ...left].map((sessionId) =>
        listSandboxFiles(sessionId)
          .then((files) => ({ sessionId, files }))
          .catch(() => ({ sessionId, files: [] })),
      ),
    ).then(([current, ...others]) => {
      if (live) {
        const rest = others.slice(0, sessions.length - 1);
        const earlier = rest.filter(({ sessionId }) => !sideSessions.includes(sessionId));
        listedKey.current = sessionKey;
        setListed({
          key: sessionKey,
          folders: [
            withoutMovedCopies(current, earlier, others.slice(rest.length), named),
            ...rest,
          ],
        });
      }
    });
    return () => {
      live = false;
    };
  }, [sessionKey, leftKey, running, uploads, sideSessions]);

  const folders = listed?.key === sessionKey ? listed.folders : NO_FOLDERS;

  // biome-ignore lint/correctness/useExhaustiveDependencies: a new chat drops the last one's files at once.
  useEffect(() => {
    setFound([]);
    useChatFiles.setState({ files: [] });
  }, [sessionKey]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: another chat cancels this one's scan, even mid-stream at the same length.
  useEffect(() => {
    const messages =
      settled ?? aui.thread().getState().messages.slice(0, settledCount);
    return scheduleChatFiles(messages, folders, setFound, {
      unmarked: chatSession && unmarkedFolder
        ? [folderSession({ sessionId: chatSession }), folderSession({ sessionId: chatSession, folder: unmarkedFolder })]
        : undefined,
    });
  }, [aui, sessionKey, settled, settledCount, folders, chatSession, unmarkedFolder]);
  useEffect(() => {
    const files = chatSession
      ? withNetEdits(found, edits, (madeIn = project?.folder) =>
          folderSession({ sessionId: chatSession, folder: madeIn }),
        )
      : found;
    useChatFiles.setState({
      files:
        ownFolder && sessionNow
          ? withoutFolderFiles(
              files,
              sessionNow,
              new Set(edits.flatMap(({ path, madeIn }) => (madeIn === undefined ? [path] : []))),
            )
          : files,
    });
  }, [found, ownFolder, chatSession, sessionNow, project?.folder, edits]);
  useEffect(() => () => useChatFiles.setState({ files: [] }), []);

  return null;
}

async function saveChatFile(file: ChatFile): Promise<void> {
  if (file.sandbox) {
    await saveSandboxFile(file.sandbox.sessionId, file.sandbox.name, file.name);
  } else if (file.dataUrl) {
    await downloadUrl(file.dataUrl, file.name);
  } else if (file.text != null) {
    await downloadFile(
      file.text,
      file.name,
      file.kind === "html"
        ? "text/html;charset=utf-8"
        : "text/plain;charset=utf-8",
    );
  }
}

const PERCENT_ESCAPE = /^%[0-9a-f]{2}$/i;

/** %XX is a raw byte, not UTF-8. */
function percentBytes(body: string): Uint8Array<ArrayBuffer> {
  const bytes: number[] = [];
  const encoder = new TextEncoder();
  for (let i = 0; i < body.length; ) {
    const escape = body.slice(i, i + 3);
    if (PERCENT_ESCAPE.test(escape)) {
      bytes.push(Number.parseInt(escape.slice(1), 16));
      i += 3;
    } else {
      const char = String.fromCodePoint(body.codePointAt(i) ?? 0);
      bytes.push(...encoder.encode(char));
      i += char.length;
    }
  }
  return Uint8Array.from(bytes);
}

export function dataUrlBlob(url: string): Blob {
  const comma = url.indexOf(",");
  const head = url.slice(5, comma);
  const body = url.slice(comma + 1);
  const bytes = head.endsWith(";base64")
    ? Uint8Array.from(atob(body), (char) => char.charCodeAt(0))
    : percentBytes(body);
  return new Blob([bytes], { type: head.split(";")[0] });
}

const isMissing = (error: unknown) => error instanceof Error && error.cause === 404;

export async function openChatFile(
  file: ChatFile,
  options: {
    view?: "preview" | "changes";
    load?: () => Promise<Blob | null>;
    current?: () => ChatFile;
    wanted?: () => boolean;
    deleted?: boolean;
  } = {},
): Promise<boolean> {
  if (!filesOpenInPanel()) return false;
  const key = file.sandbox
    ? `sandbox:${file.sandbox.sessionId}:${file.sandbox.name}`
    : `chat-file:${file.id}`;
  const html =
    file.kind === "html" || /\.html?$/i.test(file.sandbox?.name ?? "");
  // null: the edits come to nothing; undefined: leave the tab's diff alone.
  let diff = file.edits && (file.edits.join("\n") || null);
  const place = file.sandbox;
  // options.load may give null (a missing file reads as deleted); the browser's
  // refetch never does, so a null read resolves deleted and stores no refetch.
  const read = options.load ?? (place && (() => loadSandboxFile(place.sessionId, place.name)));
  let refetch: (() => Promise<Blob>) | undefined;
  let view: FileViewMode | undefined = diff ? (options.view ?? "changes") : undefined;
  let found: Blob | null;
  if (options.deleted) {
    found = null;
  } else if (read) {
    try {
      const request = read() as Promise<Blob | null>;
      const bytes = await request;
      found = bytes;
      if (bytes !== null && diff && borrowedNewerFile(request as Promise<Blob>, bytes)) {
        diff = undefined;
        // A Changes click should reveal the new source without executing HTML.
        if (view === "changes") view = "source";
      }
      if (bytes !== null) {
        // Reload re-runs the same reader: the caller's load when it gave one,
        // else a fresh sandbox read of this file.
        const callerLoad = options.load as (() => Promise<Blob>) | undefined;
        refetch =
          callerLoad && read === callerLoad
            ? callerLoad
            : place
              ? () => loadSandboxFile(place.sessionId, place.name)
              : undefined;
      }
    } catch (error) {
      if (!file.edits?.length || !isMissing(error)) throw error;
      diff ||= `@@ @@\n\\ ${translate("chatExtras.edits.noLines")}`;
      found = null;
    }
  } else if (file.dataUrl) {
    found = dataUrlBlob(file.dataUrl);
  } else if (file.text != null) {
    found = new Blob([file.text], { type: "text/plain" });
  } else {
    return false;
  }
  if (options.wanted?.() === false) return false;
  const deleted = found === null;
  const blob = found ?? new Blob([""], { type: "text/plain" });
  // A file that could not be read shows its diff, even when preview was asked for.
  if (deleted) view = "changes";
  if (refetch) {
    rereadFileWith(html ? `html:${key}` : key, (wanted) => {
      const listed = useChatFiles.getState().files.find(({ id }) => id === file.id);
      return openChatFile(options.current?.() ?? listed ?? file, { ...options, wanted });
    });
  }
  if (html) {
    openHtmlInBrowser({
      deleted,
      sandbox: place && { sessionId: place.sessionId, file: place.name },
      key,
      name: file.name,
      code: decodeHtmlAttachmentBytes(new Uint8Array(await blob.arrayBuffer())),
      diff,
      refetch,
      view: view ?? (diff ? "changes" : "preview"),
    });
    return true;
  }
  const opaque = !blob.type || blob.type === "application/octet-stream";
  const plain = opaque && !canShowFile(file.name, "application/octet-stream") && (await looksLikeText(blob));
  const contentType = opaque ? (plain ? "text/plain" : undefined) : blob.type;
  const sandbox = place && { sessionId: place.sessionId, file: place.name };
  openFileInBrowser({ blob, name: file.name, contentType, key, diff, sandbox, deleted, refetch });
  const tabId = useBrowserStore.getState().activeTabId;
  if ((diff || view) && tabId) {
    useBrowserStore.getState().setFileView(tabId, { mode: view ?? "changes", ...(view === "changes" ? { wrap: true } : {}) });
  }
  return true;
}

function findFileTarget(
  message: HTMLElement,
  file: ChatFile,
): HTMLElement | null {
  const location = file.location;
  if (!location) return null;
  if ("blockIndex" in location) {
    return findChatSnippetTarget(
      message,
      location.partIndex,
      location.blockIndex,
      location.blockCount,
    );
  }
  const path =
    file.sandbox && sandboxFilePath(file.sandbox.sessionId, file.sandbox.name);
  return findChatOutputTarget(message, location, path);
}

function useFileSize(): (file: ChatFile) => string {
  const t = useT();
  const locale = useLocale();
  return (file) => formatSize(chatFileBytes(file), locale, t) ?? "";
}

type TypeFilter =
  | "all"
  | "images"
  | "videos"
  | "audio"
  | "documents"
  | "spreadsheets"
  | "presentations"
  | "pdfs";

const TYPE_FILTERS: { value: Exclude<TypeFilter, "all">; label: TranslationKey }[] = [
  { value: "images", label: "library.tabs.images" },
  { value: "videos", label: "library.tabs.videos" },
  { value: "audio", label: "library.tabs.audio" },
  { value: "documents", label: "library.toolbar.documents" },
  { value: "spreadsheets", label: "library.toolbar.spreadsheets" },
  { value: "presentations", label: "library.toolbar.presentations" },
  { value: "pdfs", label: "library.toolbar.pdfs" },
];

const SORTS: { value: ChatFileSort; label: TranslationKey }[] = [
  { value: "newest", label: "projectsPage.newestFirst" },
  { value: "oldest", label: "projectsPage.oldestFirst" },
  { value: "name", label: "library.toolbar.sortName" },
  { value: "size", label: "library.toolbar.sortSize" },
];

function typeOf(file: ChatFile): Exclude<TypeFilter, "all"> {
  const kind =
    file.kind === "image"
      ? "image"
      : fileKind({
          name: file.sandbox?.name ?? file.name,
          contentType: file.kind === "html" ? "text/html" : "",
        });
  switch (kind) {
    case "image":
      return "images";
    case "video":
      return "videos";
    case "audio":
      return "audio";
    case "spreadsheet":
      return "spreadsheets";
    case "presentation":
      return "presentations";
    case "pdf":
      return "pdfs";
    default:
      return "documents";
  }
}

export type ChatFilesView = {
  sort: ChatFileSort;
  type: TypeFilter;
  editedOnly: boolean;
};

const DEFAULT_VIEW: ChatFilesView = {
  sort: "newest",
  type: "all",
  editedOnly: false,
};

function ViewMenu({
  files,
  view,
  onChange,
}: {
  files: ChatFile[];
  view: ChatFilesView;
  onChange: (view: ChatFilesView) => void;
}) {
  const t = useT();
  const present = new Set(files.map(typeOf));
  const types = TYPE_FILTERS.filter(({ value }) => present.has(value));
  const anyEdited = files.some((file) => file.edits?.length);
  const label = t("chatFiles.sortAndFilter");
  const changed =
    view.sort !== DEFAULT_VIEW.sort ||
    view.type !== DEFAULT_VIEW.type ||
    view.editedOnly;
  return (
    <DropdownMenu>
      <Tooltip>
        <TooltipPrimitive.Trigger asChild={true}>
          <DropdownMenuTrigger asChild={true}>
            <button
              type="button"
              aria-label={label}
              className={cn(
                CHAT_FILE_ICON_BUTTON,
                "ms-auto data-open:bg-accent data-open:text-foreground",
                changed && "bg-accent text-foreground",
              )}
            >
              <HugeiconsIcon
                icon={FilterMailIcon}
                strokeWidth={1.75}
                className="size-4"
              />
            </button>
          </DropdownMenuTrigger>
        </TooltipPrimitive.Trigger>
        <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
          {label}
        </TooltipContent>
      </Tooltip>
      <DropdownMenuContent
        align="end"
        sideOffset={4}
        className="library-menu w-max min-w-44"
        onCloseAutoFocus={(event) => event.preventDefault()}
      >
        <DropdownMenuLabel className="px-3 pb-1 pt-2 font-normal text-muted-foreground">
          {t("library.toolbar.sort")}
        </DropdownMenuLabel>
        {SORTS.map(({ value, label: sortLabel }) => (
          <SortRadio
            key={value}
            label={t(sortLabel)}
            checked={view.sort === value}
            onSelect={() => onChange({ ...view, sort: value })}
          />
        ))}
        {types.length > 1 && (
          <>
            <DropdownMenuSeparator className="mx-3" />
            <DropdownMenuLabel className="px-3 pb-1 pt-2 font-normal text-muted-foreground">
              {t("library.toolbar.fileType")}
            </DropdownMenuLabel>
            <SortRadio
              label={t("chatFiles.allTypes")}
              checked={view.type === "all"}
              onSelect={() => onChange({ ...view, type: "all" })}
            />
            {types.map(({ value, label: typeLabel }) => (
              <SortRadio
                key={value}
                label={t(typeLabel)}
                checked={view.type === value}
                onSelect={() => onChange({ ...view, type: value })}
              />
            ))}
          </>
        )}
        {anyEdited && (
          <>
            <DropdownMenuSeparator className="mx-3" />
            <DropdownMenuCheckboxItem
              checked={view.editedOnly}
              onCheckedChange={(checked) =>
                onChange({ ...view, editedOnly: checked === true })
              }
            >
              {t("chatFiles.editedOnly")}
            </DropdownMenuCheckboxItem>
          </>
        )}
        {changed && (
          <>
            <DropdownMenuSeparator className="mx-3" />
            <DropdownMenuItem onSelect={() => onChange(DEFAULT_VIEW)}>
              {t("library.toolbar.clearFilters")}
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function OpenInPanelButton({ onOpened }: { onOpened: () => void }) {
  const t = useT();
  if (!panelViewsAvailable()) return null;
  const label = t("browser.surfaces.openInPanel");
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={() => {
            onOpened();
            useBrowserStore.getState().openSurface({ surface: "files" });
          }}
          className={CHAT_FILE_ICON_BUTTON}
        >
          <HugeiconsIcon
            icon={LayoutAlignRightIcon}
            strokeWidth={1.75}
            className="size-4"
          />
        </button>
      </TooltipPrimitive.Trigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

function Highlighted({ text, query }: { text: string; query: string }) {
  const ranges = matchRanges(text, query);
  if (!ranges.length) return <>{text}</>;
  const parts: ReactNode[] = [];
  let at = 0;
  for (const [start, end] of ranges) {
    if (start > at) parts.push(text.slice(at, start));
    parts.push(
      <mark key={start} className="bg-transparent font-semibold text-foreground">
        {text.slice(start, end)}
      </mark>,
    );
    at = end;
  }
  if (at < text.length) parts.push(text.slice(at));
  return <>{parts}</>;
}

function RowThumb({ file }: { file: ChatFile }) {
  const source = chatFilePreviewSource(file);
  const tooLarge = (file.sizeBytes ?? 0) > MAX_CHAT_IMAGE_BYTES;
  const { ref, state } = useSandboxImage<HTMLSpanElement>(
    file.sandbox && source && !tooLarge ? source : null,
    undefined,
    MAX_CHAT_IMAGE_BYTES,
  );
  const src =
    state.status === "loaded" ? state.url : file.sandbox ? null : source;
  const [failed, setFailed] = useState(false);
  return (
    <span ref={ref} className="grid size-4 shrink-0 place-items-center">
      {src && !failed ? (
        <img
          src={src}
          alt=""
          draggable={false}
          onError={() => setFailed(true)}
          className="size-4 rounded-[3px] object-cover"
        />
      ) : (
        <ChatFileIcon file={file} />
      )}
    </span>
  );
}

function useFileActions(file: ChatFile, onJump: JumpToMessage) {
  const t = useT();
  const save = () =>
    saveChatFile(file).catch((error) => {
      if (!isDownloadCancelled(error)) {
        toast.error(t("chatFiles.saveFailed", { name: file.name }));
      }
    });
  const { messageId } = file;
  const jump = messageId
    ? () => onJump(messageId, (message) => findFileTarget(message, file))
    : null;
  return { save, jump };
}

function FileActions({
  file,
  onJump,
  className,
}: {
  file: ChatFile;
  onJump: JumpToMessage;
  className?: string;
}) {
  const t = useT();
  const { save } = useFileActions(file, onJump);
  return (
    <div className={cn("flex shrink-0 items-center", className)}>
      <button
        type="button"
        onClick={save}
        className={CHAT_FILE_ICON_BUTTON}
        aria-label={t("chatFiles.download", { name: file.name })}
      >
        <HugeiconsIcon
          icon={Download01Icon}
          strokeWidth={1.75}
          className="size-4"
        />
      </button>
    </div>
  );
}


/** Not a prop: a new letter would draw every far row again. */
const RowQuery = createContext("");

function FileName({ file, marked = false }: { file: ChatFile; marked?: boolean }) {
  const query = marked ? use(RowQuery) : "";
  const path = file.sandbox?.name ?? "";
  const folder = path.includes("/") ? path.slice(0, path.lastIndexOf("/") + 1) : "";
  const dot = file.name.lastIndexOf(".");
  const stem = dot > 0 ? file.name.slice(0, dot) : file.name;
  const extension = dot > 0 ? file.name.slice(dot) : "";
  return (
    <>
      {folder && <span className="text-muted-foreground">{folder}</span>}
      <Highlighted text={stem} query={query} />
      {extension && (
        <span className="text-muted-foreground">
          <Highlighted text={extension} query={query} />
        </span>
      )}
    </>
  );
}

// WebKit before Safari 26 cannot find text in a skipped row.
const SKIP_FAR_ROWS = engineFindsSkippedContent();
const ROW_HEIGHT = "round(up, 1lh + 16px * var(--ui-space-scale, 1), 1px)";
const HEADING_HEIGHT = "(var(--text-xs) * var(--text-xs--line-height) + 16px * var(--ui-space-scale, 1))";
const LONG_SECTION = 20;

const skipWhenFar = (height: string): CSSProperties | undefined =>
  SKIP_FAR_ROWS
    ? { contentVisibility: "auto", containIntrinsicBlockSize: `auto calc(${height})` }
    : undefined;

const SKIP_FAR_ROW = skipWhenFar(ROW_HEIGHT);
const FIRST_ROWS = 40;
const LATER_ROWS = { first: FIRST_ROWS, turn: "text" } as const;

function RowSize({ file }: { file: ChatFile }) {
  return (
    <span className="me-[calc(30px*var(--ui-space-scale,1))] hidden shrink-0 text-xs tabular-nums text-muted-foreground [@media(hover:hover)]:group-focus-within/row:inline [@media(hover:hover)]:group-hover/row:inline">
      {useFileSize()(file)}
    </span>
  );
}

/** Far rows keep their name for find in page and screen readers; once built, the name must stay the same element or a found match loses its mark. */
const ChatFileRow = memo(function ChatFileRow({
  file,
  order,
  onJump,
  onOpened,
  style,
}: {
  file: ChatFile;
  order: number;
  onJump: JumpToMessage;
  onOpened: () => void;
  style?: CSSProperties;
}) {
  const t = useT();
  const { save, jump } = useFileActions(file, onJump);
  const row = useRef<HTMLLIElement>(null);
  const stage = useBuilt(row, order, LATER_ROWS);
  const near = stage === "built";
  const edited = Boolean(file.edits?.length);
  const open = () => {
    openChatFile(file)
      .then((opened) => {
        if (opened) onOpened();
        else if (jump) jump();
        else void save();
      })
      .catch(() => toast.error(t("linkMenu.openFailed", { name: file.name })));
  };
  return (
    <li
      ref={row}
      style={style}
      className="group/row relative flex items-center rounded-full transition-colors hover:bg-accent"
    >
      <button
        type="button"
        data-chat-file={file.id}
        onClick={open}
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && jump) {
            event.preventDefault();
            jump();
          }
        }}
        className="flex min-h-menu-row min-w-0 flex-1 items-center gap-2.5 rounded-full px-3 py-2 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none"
      >
        {!near ? (
          <span className="size-4 shrink-0" />
        ) : file.kind === "image" && chatFilePreviewSource(file) !== null ? (
          <RowThumb key={file.messageId} file={file} />
        ) : (
          <ChatFileIcon file={file} />
        )}
        <span dir="auto" className="min-w-0 flex-1 truncate text-sm">
          {stage === "empty" ? "\u00a0" : <FileName file={file} marked={near} />}
        </span>
        {edited && (
          <span className="shrink-0 text-xs text-muted-foreground [@media(hover:hover)]:group-focus-within/row:hidden [@media(hover:hover)]:group-hover/row:hidden">
            {t("chatFiles.edited")}
          </span>
        )}
        {near && <RowSize file={file} />}
      </button>
      {near && (
        <FileActions
          file={file}
          onJump={onJump}
          className="absolute inset-y-0 end-1.5 opacity-0 transition-opacity group-focus-within/row:opacity-100 group-hover/row:opacity-100 [@media(any-pointer:coarse)]:static [@media(any-pointer:coarse)]:opacity-100"
        />
      )}
    </li>
  );
});

function listItems(list: HTMLElement | null): HTMLElement[] {
  return Array.from(
    list?.querySelectorAll<HTMLElement>("h3 button, [data-chat-file]") ?? [],
  );
}

function ChatFilesContents({
  files,
  onJump,
  onOpened,
  view,
  onViewChange,
  search,
  panel = false,
  onBack,
}: {
  files: ChatFile[];
  onJump: JumpToMessage;
  onOpened: () => void;
  view: ChatFilesView;
  onViewChange: (view: ChatFilesView) => void;
  search: RefObject<HTMLInputElement | null>;
  panel?: boolean;
  onBack?: () => void;
}) {
  const t = useT();
  const locale = useLocale();
  const [query, setQuery] = useState("");
  const list = useRef<HTMLDivElement>(null);
  const groups = useMemo(
    () =>
      arrangeChatFiles(
        files,
        query,
        view.sort,
        (file) =>
          (view.type === "all" || typeOf(file) === view.type) &&
          (!view.editedOnly || Boolean(file.edits?.length)),
      ),
    [files, query, view],
  );
  const firstOrder = useMemo(() => {
    const first = [0];
    for (const { files } of groups) first.push((first.at(-1) ?? 0) + files.length);
    return first;
  }, [groups]);
  const shownCount = firstOrder.at(-1) ?? 0;
  const narrowed =
    query.trim() !== "" || view.type !== "all" || view.editedOnly;
  const fades = useScrollFades();
  const flat = groups[0]?.flat === true;
  const attachList = useCallback(
    (node: HTMLDivElement | null) => {
      list.current = node;
      fades.attach(node);
    },
    [fades.attach],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: re-measure when the rows change.
  useLayoutEffect(() => fades.refresh(), [groups, fades.refresh]);
  const clearAll = () => {
    setQuery("");
    onViewChange({ ...view, type: "all", editedOnly: false });
    search.current?.focus();
  };
  const navigateRows = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const { key } = event;
    if (
      key !== "ArrowDown" &&
      key !== "ArrowUp" &&
      key !== "Home" &&
      key !== "End"
    ) {
      return;
    }
    const items = listItems(list.current);
    const target = event.target as HTMLElement;
    const current = items.indexOf(
      target.closest("li")?.querySelector<HTMLElement>("[data-chat-file]") ??
        target,
    );
    let next: HTMLElement | null | undefined;
    if (key === "Home") {
      next = items[0];
    } else if (key === "End") {
      next = items.at(-1);
    } else if (key === "ArrowUp") {
      next = current === 0 ? search.current : items[current - 1];
    } else {
      next = items[current + 1];
    }
    event.preventDefault();
    next?.focus();
  };

  return (
    <div
      className={cn(
        "relative flex min-h-0 flex-col p-3",
        panel
          ? "size-full"
          : "w-80 max-w-[calc(100vw-1rem)] max-h-(--radix-popover-content-available-height)",
      )}
    >
      <div className={cn("flex items-center gap-2 pe-1 pb-2", onBack ? "ps-0.5" : "ps-3")}>
        {onBack ? (
          <button
            type="button"
            onClick={onBack}
            aria-label={t("browser.siteInfo.back")}
            className={cn(CHAT_FILE_ICON_BUTTON, "-me-1")}
          >
            <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={1.75} className="size-4" />
          </button>
        ) : null}
        <p className="min-w-0 truncate text-sm font-medium">
          {t("chatFiles.title")}
        </p>
        <span className="shrink-0 text-sm tabular-nums text-muted-foreground">
          {files.length.toLocaleString(locale)}
        </span>
        <ViewMenu files={files} view={view} onChange={onViewChange} />
        {panel ? null : <OpenInPanelButton onOpened={onOpened} />}
      </div>
      <label className="flex h-[calc(32px*var(--ui-space-scale,1))] shrink-0 items-center gap-2 rounded-full bg-muted ps-3 pe-2">
        <HugeiconsIcon
          icon={Search01Icon}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        <input
          ref={search}
          type="search"
          dir="auto"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (
              event.key === "ArrowDown" &&
              !isImeComposing(event.nativeEvent)
            ) {
              event.preventDefault();
              listItems(list.current)[0]?.focus();
            }
          }}
          aria-label={t("chatFiles.search")}
          placeholder={t("chatFiles.search")}
          className="h-full w-full min-w-0 bg-transparent text-ui-14 outline-none placeholder:text-muted-foreground [&::-webkit-search-cancel-button]:hidden"
        />
        {narrowed && (
          <output
            aria-live="polite"
            className="shrink-0 text-xs tabular-nums text-muted-foreground"
          >
            {t("chatFiles.resultCount", {
              count: shownCount.toLocaleString(locale),
              total: files.length.toLocaleString(locale),
            })}
          </output>
        )}
        {query && (
          <button
            type="button"
            onClick={() => {
              setQuery("");
              search.current?.focus();
            }}
            className="grid size-5 shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none"
            aria-label={t("projectsPage.clearSearch")}
          >
            <HugeiconsIcon
              icon={Cancel01Icon}
              strokeWidth={1.75}
              className="size-3.5"
            />
          </button>
        )}
      </label>
      <div
        ref={attachList}
        onScroll={fades.onScroll}
        onKeyDown={navigateRows}
        className={cn(
          "chat-files-list panel-scroll-fade-action mt-2 min-h-0 overflow-y-auto overscroll-contain",
          panel ? "flex-1" : "max-h-80",
          flat ? fades.className : fades.className.replace("is-scrolled", ""),
        )}
      >
        {groups.length === 0 && (
          <div
            role="status"
            className="flex flex-col items-center gap-2 px-3 py-6 text-center"
          >
            <p className="text-sm text-muted-foreground">
              {t("shell.commandPalette.noResults")}
            </p>
            <Button type="button" variant="ghost" size="sm" onClick={clearAll}>
              {t(
                query
                  ? "projectsPage.clearSearch"
                  : "library.toolbar.clearFilters",
              )}
            </Button>
          </div>
        )}
        <RowQuery value={query}>
        {groups.map(({ promptId, promptText, files: groupFiles, flat: isFlat }, at) => {
          const label =
            promptId === null
              ? t("chatFiles.otherFiles")
              : userPromptPreview(promptText) || t("rewind.attachmentOnly");
          const long = isFlat || groupFiles.length > LONG_SECTION;
          return (
            <section
              key={
                isFlat
                  ? "flat"
                  : promptId === null
                    ? "other"
                    : `prompt:${promptId}`
              }
              style={
                long
                  ? undefined
                  : skipWhenFar(`${HEADING_HEIGHT} + ${groupFiles.length} * ${ROW_HEIGHT}`)
              }
            >
              {!isFlat && (
                <h3
                  className={cn(
                    "sticky top-0 z-[1] px-3 py-2 text-xs text-muted-foreground",
                    panel ? "bg-background" : "bg-popover",
                  )}
                >
                  {promptId === null ? (
                    <span className="block truncate">{label}</span>
                  ) : (
                    <button
                      type="button"
                      aria-description={t("chatFiles.showInChat")}
                      onClick={() => onJump(promptId)}
                      className="block max-w-full truncate rounded-sm text-start transition-colors hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none"
                    >
                      <span dir="auto">{label}</span>
                    </button>
                  )}
                </h3>
              )}
              <ul>
                {groupFiles.map((file, index) => (
                  <ChatFileRow
                    key={file.id}
                    file={file}
                    // One order for all far rows: a shorter list would register each of them again.
                    order={Math.min((firstOrder[at] ?? 0) + index, FIRST_ROWS)}
                    onJump={onJump}
                    onOpened={onOpened}
                    style={long ? SKIP_FAR_ROW : undefined}
                  />
                ))}
              </ul>
            </section>
          );
        })}
        </RowQuery>
      </div>
      <ListScrollbar
        target={list}
        edge={true}
        thumbClassName="composer-list-thumb w-[calc(6px*var(--ui-space-scale,1))] group-hover/bar:w-[calc(8px*var(--ui-space-scale,1))]"
      />
    </div>
  );
}

export function useFilesProjectTurns(): number {
  return useFilesProject((state) => state.turns);
}

export function useFilesProjectId(): string | null {
  return useFilesProject((state) => state.projectId);
}

const ProjectFilesPanel = lazy(() =>
  import("./project-files-panel").then((module) => ({ default: module.ProjectFilesPanel })),
);

function ChatFilesList() {
  const t = useT();
  const files = useChatFiles((state) => state.files);
  const [view, setView] = useState<ChatFilesView>(DEFAULT_VIEW);
  const search = useRef<HTMLInputElement>(null);
  if (files.length === 0) {
    return (
      <div className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {t("browser.surfaces.filesEmpty")}
      </div>
    );
  }
  return (
    <ChatFilesContents
      files={files}
      onJump={requestJumpToMessage}
      onOpened={() => undefined}
      view={view}
      onViewChange={setView}
      search={search}
      panel={true}
    />
  );
}

const useFilesSource = create<{ source: "chat" | "project" | null }>(() => ({ source: null }));

export function openProjectFolderFiles(): void {
  useFilesSource.setState({ source: "project" });
  const { activeTabId, openSurface } = useBrowserStore.getState();
  openSurface({ surface: "files" }, activeTabId ?? undefined);
}

export function ChatFilesPanel() {
  const t = useT();
  const projectId = useFilesProject((state) => state.projectId);
  const hasFiles = useChatFiles((state) => state.files.length > 0);
  const canAddFolder = useCanAddFolder();
  const source = useFilesSource((state) => state.source) ?? (hasFiles ? "chat" : "project");
  const setSource = (value: "chat" | "project") => useFilesSource.setState({ source: value });
  const edits = useChatEdits().filter(({ madeIn }) => madeIn === undefined);
  const turns = useFilesProject((state) => state.turns);
  if (!projectId && !hasFiles) {
    return <ChooseFolder title={t("browser.surfaces.filesEmpty")} onChosen={openProjectFolderFiles} />;
  }
  if (!projectId && !canAddFolder) return <ChatFilesList />;
  return (
    <div className="flex size-full min-h-0 flex-col">
      <div className="flex shrink-0 px-3 pt-3">
        <SegmentedControl
          value={source}
          options={[
            { value: "chat", label: t("browser.surfaces.filesChat") },
            { value: "project", label: t("browser.surfaces.filesProject") },
          ]}
          onValueChange={setSource}
          ariaLabel={t("browser.surfaces.files")}
          size="compact"
          className="w-auto [&>label]:flex-auto"
        />
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto">
        {source === "chat" ? (
          <ChatFilesList />
        ) : !projectId ? (
          <ChooseFolder onChosen={openProjectFolderFiles} />
        ) : (
          <Suspense fallback={null}>
            <div className="p-3">
              <ProjectFilesPanel
                projectId={projectId}
                className="mt-0 rounded-none bg-transparent p-0 dark:bg-transparent"
                changedByChat={changedByChat(edits)}
                refreshKey={`${turns}:${edits.reduce((sum, file) => sum + file.edits.length, 0)}`}
                onOpenChange={(path, status) => {
                  openProjectChange(projectId, path, status).catch(() =>
                    toast.error(t("browser.surfaces.editsOpenFailed", { name: path })),
                  );
                }}
                onOpenFile={(path) => {
                  const edited = edits.find((file) => file.path === path);
                  const open = edited
                    ? openEditedFile(projectId, edited, "preview")
                    : openProjectFile(projectId, path);
                  open.catch(() => toast.error(t("browser.surfaces.editsOpenFailed", { name: path })));
                }}
              />
            </div>
          </Suspense>
        )}
      </div>
    </div>
  );
}

function changedByChat(edits: readonly EditedFile[]): ReadonlyMap<string, "A" | "M"> {
  return new Map(stillChanged(edits).map((file) => [file.path, file.created ? "A" : "M"]));
}

function editSession(madeIn?: number): string {
  const { session, folder } = useEditsStore.getState();
  return folderSession({ sessionId: session, folder: madeIn ?? folder });
}

export function readEditedFile(
  projectId: string | null,
  path: string,
  madeIn?: number,
): Promise<Blob> {
  return projectId
    ? readProjectFile(projectId, path, madeIn)
    : loadSandboxFile(editSession(madeIn), path);
}

export async function openEditedFile(
  projectId: string | null,
  file: EditedFile,
  view: "preview" | "changes",
): Promise<boolean> {
  const { threadId, latest, folder: folderNow } = useEditsStore.getState();
  const sessionId = editSession(file.madeIn);
  const folder = file.madeIn ?? folderNow;
  const list = latest.includes(file) ? "latest" : "files";
  const fileNow = (): EditedFile => {
    const state = useEditsStore.getState();
    const now =
      state.threadId === threadId &&
      state[list].find(({ path, madeIn }) => path === file.path && madeIn === file.madeIn);
    return now || file;
  };
  const current = (): ChatFile => ({
    id: `edit:${file.path}`,
    name: file.name,
    kind: "file",
    messageId: null,
    prompt: null,
    sandbox: { sessionId, name: file.path },
    edits: [unifiedDiff(fileNow())],
  });
  return openChatFile(current(), {
    view,
    current,
    load: () => readEditedFile(projectId, file.path, folder),
  });
}

export function withCutOffNote<T extends { diff: string | null; truncated: boolean }>(read: T): T {
  if (!read.truncated || !read.diff) return read;
  const note = translate("chatExtras.edits.cutOff");
  return { ...read, diff: `${read.diff.replace(/\n$/, "")}\n\\ ${note}` };
}

export async function readProjectDiff(
  ...args: Parameters<typeof getProjectFileDiff>
): Promise<ProjectFileDiff> {
  return withCutOffNote(await getProjectFileDiff(...args));
}

export async function openProjectChange(
  projectId: string,
  path: string,
  status: ProjectChangeStatus,
  scope?: ProjectChangeScope,
): Promise<boolean> {
  const { folder, sessionId } = projectFolder(projectId);
  const { diff } = await readProjectDiff(projectId, path, scope);
  const deleted = status === "deleted";
  if (!diff && !deleted) return openProjectFile(projectId, path);
  return openChatFile(
    {
      id: `change:${path}`,
      name: path.split("/").pop() || path,
      kind: "file",
      messageId: null,
      prompt: null,
      sandbox: { sessionId, name: path },
      edits: diff ? [diff] : undefined,
    },
    {
      view: "changes",
      load: () => (deleted ? Promise.resolve(null) : readProjectFile(projectId, path, folder)),
    },
  );
}

export async function openProjectFile(projectId: string, path: string): Promise<boolean> {
  const { folder, sessionId } = projectFolder(projectId);
  const opened = await openChatFile({
    id: `project:${path}`,
    name: path.split("/").pop() || path,
    kind: "file",
    messageId: null,
    prompt: null,
    sandbox: { sessionId, name: path },
  }, { load: () => readProjectFile(projectId, path, folder) });
  const { activeTabId, fileViews, setFileView } = useBrowserStore.getState();
  if (opened && activeTabId && fileViews[activeTabId]?.mode === "changes")
    setFileView(activeTabId, { mode: "preview" });
  return opened;
}

export function FilesProjectBridge() {
  const projectId = useChatProjectScope();
  useEffect(() => {
    useFilesProject.setState({ projectId });
    return () => useFilesProject.setState({ projectId: null });
  }, [projectId]);
  const running = useAuiState(({ thread }) => thread.isRunning);
  useEffect(() => {
    window.addEventListener("focus", rereadProject);
    sandboxUploadListeners.add(rereadProject);
    return () => {
      window.removeEventListener("focus", rereadProject);
      sandboxUploadListeners.delete(rereadProject);
    };
  }, []);
  useEffect(() => (running ? rereadProject : undefined), [running]);
  const tasks = useChatTasks()
    .filter(({ state }) => state === "running")
    .map(({ id }) => id)
    .join();
  useEffect(() => (tasks ? rereadProject : undefined), [tasks]);
  return null;
}

function SummaryFileRow({ file, onJump, onOpened }: { file: ChatFile; onJump: JumpToMessage; onOpened: () => void }) {
  const t = useT();
  const { save, jump } = useFileActions(file, onJump);
  const open = () => {
    openChatFile(file)
      .then((opened) => {
        if (opened) onOpened();
        else if (jump) jump();
        else void save();
      })
      .catch(() => toast.error(t("linkMenu.openFailed", { name: file.name })));
  };
  return (
    <SummaryRow
      data={file.id}
      icon={
        file.kind === "image" && chatFilePreviewSource(file) !== null ? (
          <span className={cn(SUMMARY_ICON, "grid place-items-center [&>span]:size-full [&_img]:size-full")}>
            <RowThumb key={file.messageId} file={file} />
          </span>
        ) : (
          <ChatFileIcon file={file} className={SUMMARY_ICON} />
        )
      }
      label={<FileName file={file} />}
      onClick={open}
    />
  );
}

function SummaryOutputs({
  files,
  outputs,
  onJump,
  onOpened,
  onViewAll,
}: {
  files: ChatFile[];
  outputs: ChatFile[];
  onJump: JumpToMessage;
  onOpened: () => void;
  onViewAll: () => void;
}) {
  const t = useT();
  return (
    <>
      {outputs.slice(0, SUMMARY_PREVIEW_ROWS).map((file) => (
        <SummaryFileRow key={file.id} file={file} onJump={onJump} onOpened={onOpened} />
      ))}
      {files.length > Math.min(outputs.length, SUMMARY_PREVIEW_ROWS) ? (
        <SummaryViewAll
          label={t("chatFiles.summary.viewAll", { count: files.length })}
          onClick={onViewAll}
        />
      ) : null}
    </>
  );
}

function SummaryScroll({ docked, children }: { docked: boolean; children: ReactNode }) {
  const list = useRef<HTMLDivElement>(null);
  return (
    <div className={cn("relative flex min-h-0 flex-col", docked && "size-full")}>
      <div
        ref={list}
        data-summary-scroll=""
        className={cn(
          "chat-files-list min-h-0 overflow-y-auto overscroll-contain px-[calc(14px*var(--ui-space-scale,1))] py-[calc(16px*var(--ui-space-scale,1))]",
          docked && "flex-1 !px-[calc(8px*var(--ui-space-scale,1))] !pt-[calc(6px*var(--ui-space-scale,1))]",
        )}
      >
        {children}
      </div>
      <ListScrollbar
        target={list}
        edge={true}
        inset={docked ? 4 : 20}
        thumbClassName={
          docked
            ? "composer-list-thumb w-[calc(6px*var(--ui-space-scale,1))] group-hover/bar:w-[calc(8px*var(--ui-space-scale,1))]"
            : undefined
        }
      />
    </div>
  );
}

export function useActivityShown(): boolean {
  const hasFiles = useChatFiles((state) => state.files.length > 0);
  return useChatHasMessages() || hasFiles;
}

export function ActivityPages({
  page,
  onPage,
  onClose,
  search,
  docked,
}: {
  page: "summary" | "files";
  onPage: (page: "summary" | "files") => void;
  onClose: () => void;
  search: RefObject<HTMLInputElement | null>;
  docked: boolean;
}) {
  const files = useChatFiles((state) => state.files);
  const [view, setView] = useState<ChatFilesView>(DEFAULT_VIEW);
  const outputs = useMemo(() => summaryOutputs(files), [files]);
  const jump: JumpToMessage = (messageId, findTarget) => {
    onClose();
    requestJumpToMessage(messageId, findTarget);
  };
  if (page === "files" && files.length > 0)
    return (
      <ChatFilesContents
        files={files}
        onJump={jump}
        onOpened={onClose}
        view={view}
        onViewChange={setView}
        search={search}
        onBack={() => onPage("summary")}
        panel={docked}
      />
    );
  return (
    <SummaryScroll docked={docked}>
      <ChatSummaryPage
        outputs={
          outputs.length > 0 ? (
            <SummaryOutputs
              files={files}
              outputs={outputs}
              onJump={jump}
              onOpened={onClose}
              onViewAll={() => onPage("files")}
            />
          ) : null
        }
        onJump={(messageId) => jump(messageId)}
        onClose={onClose}
      />
    </SummaryScroll>
  );
}

export function ChatFilesMenu() {
  const t = useT();
  const hasFiles = useChatFiles((state) => state.files.length > 0);
  const shown = useActivityShown();
  const fits = useActivitySidebarFits();
  const docked = useActivitySidebarShown();
  const dockedPage = useActivitySidebar((state) => state.page);
  const [open, setOpen] = useState(false);
  // A new key per open resets the search without cutting the close animation.
  const [openCount, setOpenCount] = useState(0);
  const [page, setPage] = useState<"summary" | "files">("summary");
  const openedByTouch = useRef(false);
  const search = useRef<HTMLInputElement>(null);
  const changeOpen = (next: boolean, to: "summary" | "files" = "summary") => {
    setOpen(next);
    if (next) {
      setPage(to);
      setOpenCount((count) => count + 1);
    }
  };
  useShortcut(
    "openChatFiles",
    () => {
      openedByTouch.current = false;
      if (!fits) return changeOpen(!open, "files");
      if (docked && dockedPage === "files") return useActivitySidebar.setState({ open: false });
      showActivitySidebar("files");
      window.requestAnimationFrame(() =>
        document.querySelector<HTMLElement>('[data-slot="activity-sidebar"] input[type="search"]')?.focus(),
      );
    },
    { enabled: hasFiles },
  );
  if (!shown) {
    if (open) {
      setOpen(false);
    }
    return null;
  }
  const filesPage = page === "files" && hasFiles;
  const title = t("chatFiles.summary.title");
  return (
    <Popover open={open && !fits} onOpenChange={(next) => changeOpen(next)}>
      <Tooltip>
        <TooltipPrimitive.Trigger asChild={true}>
          <PopoverTrigger asChild={true}>
            <button
              type="button"
              className={cn(
                CHAT_MENU_TRIGGER,
                "aria-pressed:bg-nav-surface-hover aria-pressed:text-foreground",
              )}
              aria-label={title}
              aria-pressed={docked}
              data-chat-summary-trigger=""
              onClick={(event) => {
                openedByTouch.current = isTouchClick(event);
                if (!fits) return;
                event.preventDefault();
                setOpen(false);
                if (docked) useActivitySidebar.setState({ open: false });
                else showActivitySidebar("summary");
              }}
            >
              <HugeiconsIcon
                icon={ListIcon}
                strokeWidth={1.75}
                className="size-icon"
              />
            </button>
          </PopoverTrigger>
        </TooltipPrimitive.Trigger>
        <TooltipContent
          side="bottom"
          sideOffset={6}
          className="tooltip-compact"
        >
          {title}
        </TooltipContent>
      </Tooltip>
      <PopoverContent
        key={`${openCount}:${filesPage ? "files" : "summary"}`}
        align="end"
        sideOffset={6}
        collisionPadding={{ top: 16, bottom: 16 }}
        aria-label={filesPage ? t("chatFiles.title") : title}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          if (filesPage && !openedByTouch.current) {
            search.current?.focus();
          }
        }}
        onEscapeKeyDown={(event) => {
          if (isImeComposing(event)) event.preventDefault();
        }}
        className={cn(
          "chat-files-popover gap-0 ring-0",
          filesPage
            ? "menu-soft-surface w-fit max-w-[calc(100vw-1rem)] overflow-hidden p-0"
            : "unsloth-plus-menu w-[calc(340px*var(--ui-space-scale,1))] max-w-[calc(100vw-1rem)] overflow-hidden !p-0",
        )}
        style={
          filesPage
            ? undefined
            : { maxHeight: "min(calc(var(--radix-popover-content-available-height) - 8px), calc(640px * var(--ui-space-scale, 1)))" }
        }
      >
        <ActivityPages
          page={page}
          onPage={setPage}
          onClose={() => setOpen(false)}
          search={search}
          docked={false}
        />
      </PopoverContent>
    </Popover>
  );
}
