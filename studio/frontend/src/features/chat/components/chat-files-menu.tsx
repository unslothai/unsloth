// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  listSandboxFiles,
  saveSandboxFile,
} from "@/components/assistant-ui/sandbox-download";
import { sandboxSessionIdFor } from "@/components/assistant-ui/sandbox-files";
import { sandboxUploadListeners } from "@/components/assistant-ui/sandbox-upload";
import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import {
  downloadFile,
  downloadUrl,
  isDownloadCancelled,
} from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { useAui, useAuiState } from "@assistant-ui/react";
import {
  ArrowUpDownIcon,
  BrowserIcon,
  BubbleChatIcon,
  Download01Icon,
  File01Icon,
  FolderDownloadIcon,
  Image01Icon,
  Search01Icon,
  SourceCodeIcon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import {
  type KeyboardEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { create } from "zustand";
import { useChatProjectScope } from "../chat-project-scope";
import {
  type ChatFile,
  type ChatFolder,
  groupChatFiles,
  scheduleChatFiles,
  settledMessageCount,
} from "../lib/chat-files";
import { chatFilePreviewSource } from "../lib/chat-file-preview-source";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { userPromptPreview } from "../utils/rewind";
import { ChatFilePreview } from "./chat-file-preview";
import { CHAT_MENU_TRIGGER } from "./chat-header-menu";

const useChatFiles = create<{ files: ChatFile[] }>(() => ({ files: [] }));

const KIND_ICON = {
  code: SourceCodeIcon,
  html: BrowserIcon,
  image: Image01Icon,
  file: File01Icon,
} as const;

const NO_FOLDERS: ChatFolder[] = [];

export function ChatFilesBridge() {
  // Settled messages only: a streamed token must not re-render this.
  const settled = useAuiState(({ thread }) =>
    thread.isRunning ? null : thread.messages,
  );
  // Changes when a turn is added, not per token: a chat opened mid-stream still lists its earlier files.
  const settledCount = useAuiState(({ thread }) => settledMessageCount(thread));
  const aui = useAui();
  const running = useAuiState(({ thread }) => thread.isRunning);
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);
  const projectId = useChatProjectScope();
  const threadId = remoteId ?? activeThreadId ?? undefined;
  // A chat moved into a project keeps its earlier files in its own thread folder.
  const sessionKey = [
    ...new Set([sandboxSessionIdFor(threadId, projectId), threadId]),
  ]
    .filter((id): id is string => Boolean(id))
    .join("\u0000");
  const [listed, setListed] = useState<{
    key: string;
    folders: ChatFolder[];
  } | null>(null);
  const [uploads, setUploads] = useState(0);
  const listedKey = useRef<string | null>(null);

  useEffect(() => {
    const sessions = sessionKey.split("\u0000");
    const listener = (uploaded: string) => {
      if (sessions.includes(uploaded)) {
        setUploads((count) => count + 1);
      }
    };
    sandboxUploadListeners.add(listener);
    return () => {
      sandboxUploadListeners.delete(listener);
    };
  }, [sessionKey]);

  // Re-read after each run and upload: tools write to the folder without always naming the file.
  // biome-ignore lint/correctness/useExhaustiveDependencies: uploads only triggers a re-list.
  useEffect(() => {
    if (!sessionKey || (running && listedKey.current === sessionKey)) {
      return;
    }
    let live = true;
    const sessions = sessionKey.split("\u0000");
    Promise.all(
      sessions.map((sessionId) =>
        listSandboxFiles(sessionId)
          .then((names) => ({ sessionId, names }))
          .catch(() => ({ sessionId, names: [] })),
      ),
    ).then((folders) => {
      if (live) {
        listedKey.current = sessionKey;
        setListed({ key: sessionKey, folders });
      }
    });
    return () => {
      live = false;
    };
  }, [sessionKey, running, uploads]);

  const folders = listed?.key === sessionKey ? listed.folders : NO_FOLDERS;

  // biome-ignore lint/correctness/useExhaustiveDependencies: a new chat drops the last one's files at once.
  useEffect(() => {
    useChatFiles.setState({ files: [] });
  }, [sessionKey]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: another chat cancels this one's scan, even mid-stream at the same length.
  useEffect(() => {
    const messages =
      settled ?? aui.thread().getState().messages.slice(0, settledCount);
    return scheduleChatFiles(messages, folders, (files) =>
      useChatFiles.setState({ files }),
    );
  }, [aui, sessionKey, settled, settledCount, folders]);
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

function ChatFileRow({
  file,
  active,
  onJump,
  onPreview,
  onHover,
  cancelHover,
}: {
  file: ChatFile;
  active: boolean;
  onJump: (messageId: string) => void;
  onPreview: (id: string | null) => void;
  onHover: (id: string | null) => void;
  cancelHover: () => void;
}) {
  const t = useT();
  const previewable = chatFilePreviewSource(file) !== null;
  const previewId = previewable ? file.id : null;
  const save = () =>
    saveChatFile(file).catch((error) => {
      if (!isDownloadCancelled(error)) {
        toast.error(t("chatFiles.saveFailed", { name: file.name }));
      }
    });
  return (
    <li
      className={cn(
        "flex items-center gap-1 rounded-lg hover:bg-accent",
        active && "bg-accent",
      )}
      onPointerEnter={(event) => {
        if (event.pointerType === "mouse") onHover(previewId);
      }}
      onPointerLeave={cancelHover}
    >
      <button
        type="button"
        data-chat-file={file.id}
        onClick={() => (file.messageId ? onJump(file.messageId) : save())}
        onFocus={(event) => {
          if (event.currentTarget.matches(":focus-visible"))
            onPreview(previewId);
        }}
        className="flex min-w-0 flex-1 items-center gap-2 rounded-lg min-h-8 px-2 py-1.5 text-start focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none"
        title={file.messageId ? t("chatFiles.showInChat") : undefined}
      >
        <HugeiconsIcon
          icon={KIND_ICON[file.kind]}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        <span className="truncate text-ui-13">{file.name}</span>
      </button>
      {previewable && (
        <button
          type="button"
          onClick={() => onPreview(file.id)}
          className="hidden size-8 shrink-0 items-center justify-center rounded-md text-muted-foreground hover:bg-background [@media(any-pointer:coarse)]:flex"
          aria-label={t("chatFiles.preview", { name: file.name })}
        >
          <HugeiconsIcon icon={ViewIcon} className="size-4" />
        </button>
      )}
      <button
        type="button"
        onClick={save}
        className="mr-0.5 flex size-8 shrink-0 items-center justify-center rounded-md text-muted-foreground hover:bg-background hover:text-foreground focus-visible:bg-background focus-visible:text-foreground"
        aria-label={t("chatFiles.download", { name: file.name })}
      >
        <HugeiconsIcon icon={Download01Icon} className="size-4" />
      </button>
    </li>
  );
}

function ChatFilesContents({
  files,
  onJump,
  newestFirst,
  toggleOrder,
}: {
  files: ChatFile[];
  onJump: (messageId: string) => void;
  newestFirst: boolean;
  toggleOrder: () => void;
}) {
  const t = useT();
  const [query, setQuery] = useState("");
  const [previewId, setPreviewId] = useState<string | null>(null);
  const openedByHover = useRef(false);
  const hoverTimer = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const list = useRef<HTMLDivElement>(null);
  const previewPanel = useRef<HTMLDivElement>(null);
  const groups = useMemo(
    () => groupChatFiles(files, query, newestFirst),
    [files, query, newestFirst],
  );
  const images = useMemo(
    () =>
      groups.flatMap((group) =>
        group.files.filter((file) => chatFilePreviewSource(file) !== null),
      ),
    [groups],
  );
  const index = images.findIndex((file) => file.id === previewId);
  const preview = images[index];

  const cancelHover = () => clearTimeout(hoverTimer.current);
  useEffect(() => () => clearTimeout(hoverTimer.current), []);

  const selectPreview = (id: string | null) => {
    cancelHover();
    openedByHover.current = false;
    setPreviewId(id);
  };
  const hover = (id: string | null) => {
    cancelHover();
    hoverTimer.current = setTimeout(() => {
      openedByHover.current = true;
      setPreviewId(id);
    }, 250);
  };
  const rowFor = (file: ChatFile) =>
    list.current?.querySelector<HTMLButtonElement>(
      `[data-chat-file="${CSS.escape(file.id)}"]`,
    );
  const stepPreview = (delta: number) => {
    const next = images[index + delta];
    if (!next) return;
    selectPreview(next.id);
    rowFor(next)?.scrollIntoView({ block: "nearest" });
  };
  const closePreview = () => {
    if (preview && previewPanel.current?.contains(document.activeElement)) {
      rowFor(preview)?.focus();
    }
    selectPreview(null);
  };
  const navigateRows = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    const button = (event.target as HTMLElement)
      .closest("li")
      ?.querySelector<HTMLButtonElement>("[data-chat-file]");
    if (!button || !list.current) return;
    const rows = Array.from(
      list.current.querySelectorAll<HTMLButtonElement>("[data-chat-file]"),
    );
    const current = rows.indexOf(button);
    const next = rows[current + (event.key === "ArrowDown" ? 1 : -1)];
    event.preventDefault();
    next?.focus();
  };

  return (
    <PopoverContent
      align="end"
      sideOffset={6}
      aria-label={t("chatFiles.title")}
      onPointerLeave={(event) => {
        if (
          event.pointerType === "mouse" &&
          openedByHover.current &&
          !previewPanel.current?.contains(document.activeElement)
        ) {
          selectPreview(null);
        }
      }}
      onEscapeKeyDown={(event) => {
        if (preview) {
          event.preventDefault();
          closePreview();
        }
      }}
      className={cn(
        "flex w-80 max-w-[calc(100vw-1rem)] gap-0 overflow-y-auto p-0",
        preview &&
          "sm:w-[min(45rem,calc(100vw-2rem))] sm:flex-row-reverse sm:items-stretch",
      )}
    >
      <div className="flex min-h-0 w-full min-w-0 flex-col p-2 sm:w-80 sm:max-w-full sm:shrink-0">
        <div className="flex items-center justify-between gap-2 px-1 pb-2">
          <p className="text-ui-13 font-medium">{t("chatFiles.title")}</p>
          <button
            type="button"
            className="flex items-center gap-1 rounded-md px-1.5 py-1 text-xs text-muted-foreground hover:bg-accent focus-visible:ring-1"
            onClick={toggleOrder}
            title={t("settings.data.library.sortBy")}
          >
            <HugeiconsIcon icon={ArrowUpDownIcon} className="size-3.5" />
            {t(
              newestFirst
                ? "projectsPage.newestFirst"
                : "projectsPage.oldestFirst",
            )}
          </button>
        </div>
        <label className="flex items-center gap-2 rounded-lg border border-input px-2 focus-within:ring-1 focus-within:ring-ring">
          <HugeiconsIcon
            icon={Search01Icon}
            className="size-4 shrink-0 text-muted-foreground"
          />
          <input
            type="search"
            value={query}
            onChange={(event) => {
              selectPreview(null);
              setQuery(event.target.value);
            }}
            aria-label={t("chatFiles.search")}
            placeholder={t("chatFiles.search")}
            className="h-8 w-full min-w-0 bg-transparent text-ui-13 outline-none"
          />
        </label>
        <div
          ref={list}
          onScroll={cancelHover}
          onKeyDown={navigateRows}
          className={cn(
            "mt-1 min-h-0 max-h-80 overflow-y-auto overscroll-contain",
            preview && "max-sm:max-h-[26dvh]",
          )}
        >
          {groups.length === 0 && (
            <p role="status" className="p-3 text-ui-13 text-muted-foreground">
              {t("shell.commandPalette.noResults")}
            </p>
          )}
          {groups.map(({ promptId, promptText, files: groupFiles }) => {
            const label =
              promptId === null
                ? t("chatFiles.otherFiles")
                : userPromptPreview(promptText) || t("rewind.attachmentOnly");
            return (
              <section
                key={promptId === null ? "other" : `prompt:${promptId}`}
                className="border-b py-1 last:border-b-0"
              >
                <h3 className="px-2 py-1.5 text-xs font-medium text-muted-foreground">
                  {promptId === null ? (
                    label
                  ) : (
                    <button
                      type="button"
                      title={t("chatFiles.showInChat")}
                      onClick={() => onJump(promptId)}
                      className="flex max-w-full items-center gap-2 rounded-sm text-start hover:text-foreground focus-visible:ring-1"
                    >
                      <HugeiconsIcon
                        icon={BubbleChatIcon}
                        className="size-3.5 shrink-0"
                      />
                      <span className="truncate">{label}</span>
                    </button>
                  )}
                </h3>
                <ul>
                  {groupFiles.map((file) => (
                    <ChatFileRow
                      key={file.id}
                      file={file}
                      active={file.id === preview?.id}
                      onJump={onJump}
                      onPreview={selectPreview}
                      onHover={hover}
                      cancelHover={cancelHover}
                    />
                  ))}
                </ul>
              </section>
            );
          })}
        </div>
      </div>
      {preview && (
        <div
          ref={previewPanel}
          className="min-h-0 min-w-0 border-t sm:flex-1 sm:border-t-0 sm:border-e"
        >
          <ChatFilePreview
            file={preview}
            index={index}
            count={images.length}
            onPrevious={() => stepPreview(-1)}
            onNext={() => stepPreview(1)}
            onClose={closePreview}
          />
        </div>
      )}
    </PopoverContent>
  );
}

export function ChatFilesMenu() {
  const t = useT();
  const files = useChatFiles((state) => state.files);
  const [open, setOpen] = useState(false);
  const [newestFirst, setNewestFirst] = useState(true);
  if (files.length === 0) return null;
  const jump = (messageId: string) => {
    setOpen(false);
    requestJumpToMessage(messageId);
  };
  const title = t("chatFiles.title");
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <Tooltip>
        <TooltipPrimitive.Trigger asChild={true}>
          <PopoverTrigger asChild={true}>
            <button
              type="button"
              className={CHAT_MENU_TRIGGER}
              aria-label={title}
            >
              <HugeiconsIcon
                icon={FolderDownloadIcon}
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
      {open && (
        <ChatFilesContents
          files={files}
          onJump={jump}
          newestFirst={newestFirst}
          toggleOrder={() => setNewestFirst((value) => !value)}
        />
      )}
    </Popover>
  );
}
