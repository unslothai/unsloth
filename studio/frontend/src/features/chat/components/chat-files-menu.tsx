// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  listSandboxFiles,
  saveSandboxFile,
} from "@/components/assistant-ui/sandbox-download";
import {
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
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { isTouchClick } from "@/components/ui/touch-click";
import { isImeComposing } from "@/features/settings";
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
  type KeyboardEvent as ReactKeyboardEvent,
  type RefObject,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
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
          .then((files) => ({ sessionId, files }))
          .catch(() => ({ sessionId, files: [] })),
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
  return findChatOutputTarget(
    message,
    location.partIndex,
    location.toolCallId,
    path,
  );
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
  onJump: JumpToMessage;
  onPreview: (id: string | null) => void;
  onHover: (id: string | null) => void;
  cancelHover: () => void;
}) {
  const t = useT();
  const imageId = chatFilePreviewSource(file) !== null ? file.id : null;
  const save = () =>
    saveChatFile(file).catch((error) => {
      if (!isDownloadCancelled(error)) {
        toast.error(t("chatFiles.saveFailed", { name: file.name }));
      }
    });
  return (
    <li
      className={cn(
        "flex items-center gap-1 rounded-full hover:bg-accent",
        active && "bg-[var(--chat-file-selection,var(--accent))]",
      )}
      onPointerMove={(event) => {
        // A layout shift or scroll under a still mouse also sends pointermove, with no movement.
        if (
          event.pointerType === "mouse" &&
          (event.movementX !== 0 || event.movementY !== 0)
        ) {
          onHover(imageId);
        }
      }}
      onPointerLeave={cancelHover}
      onFocus={(event) => {
        if (event.target.matches(":focus-visible")) {
          onPreview(imageId);
        }
      }}
    >
      <button
        type="button"
        data-chat-file={file.id}
        onClick={() => {
          if (file.messageId) {
            onJump(file.messageId, (message) => findFileTarget(message, file));
          } else {
            void save();
          }
        }}
        className="flex min-w-0 flex-1 items-center gap-2 rounded-full min-h-8 px-3 py-1.5 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none"
        aria-description={file.messageId ? t("chatFiles.showInChat") : undefined}
      >
        <HugeiconsIcon
          icon={KIND_ICON[file.kind]}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        <span dir="auto" className="truncate text-ui-13">
          {file.name}
        </span>
      </button>
      {imageId !== null && (
        <button
          type="button"
          onClick={() => onPreview(imageId)}
          className="hidden size-7 shrink-0 items-center justify-center rounded-full text-muted-foreground hover:bg-background focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none [@media(any-pointer:coarse)]:flex"
          aria-label={t("chatFiles.preview", { name: file.name })}
        >
          <HugeiconsIcon icon={ViewIcon} className="size-4" />
        </button>
      )}
      <button
        type="button"
        onClick={save}
        className="mr-0.5 flex size-7 shrink-0 items-center justify-center rounded-full text-muted-foreground hover:bg-background hover:text-foreground focus-visible:bg-background focus-visible:text-foreground focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none"
        aria-label={t("chatFiles.download", { name: file.name })}
      >
        <HugeiconsIcon icon={Download01Icon} className="size-4" />
      </button>
    </li>
  );
}

function fileRow(list: HTMLElement | null, id: string) {
  return list?.querySelector<HTMLButtonElement>(
    `[data-chat-file="${CSS.escape(id)}"]`,
  );
}

function listItems(list: HTMLElement | null): HTMLElement[] {
  return Array.from(
    list?.querySelectorAll<HTMLElement>("h3 button, [data-chat-file]") ?? [],
  );
}

function ChatFilesContents({
  files,
  onJump,
  newestFirst,
  toggleOrder,
  search,
  escapeHandler,
  open,
}: {
  files: ChatFile[];
  onJump: JumpToMessage;
  newestFirst: boolean;
  toggleOrder: () => void;
  search: RefObject<HTMLInputElement | null>;
  escapeHandler: RefObject<((event: KeyboardEvent) => void) | null>;
  open: boolean;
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
  const index =
    previewId === null ? -1 : images.findIndex((file) => file.id === previewId);
  const preview = images[index];

  const cancelHover = () => {
    clearTimeout(hoverTimer.current);
    hoverTimer.current = undefined;
  };
  // Stop pending mouse input as soon as dismissal starts, including outside clicks.
  useLayoutEffect(() => {
    if (open) {
      return () => clearTimeout(hoverTimer.current);
    }
  }, [open]);
  // Prev/Next can step past the fold, and opening a preview shrinks the list on narrow screens.
  useLayoutEffect(() => {
    if (previewId) {
      fileRow(list.current, previewId)?.scrollIntoView({ block: "nearest" });
    }
  }, [previewId]);

  const selectPreview = (id: string | null) => {
    cancelHover();
    openedByHover.current = false;
    setPreviewId(id);
  };
  const closePreview = () => {
    if (preview && previewPanel.current?.contains(document.activeElement)) {
      fileRow(list.current, preview.id)?.focus({ preventScroll: true });
    }
    selectPreview(null);
  };
  const hover = (id: string | null) => {
    if (!open || id === previewId) {
      cancelHover();
      return;
    }
    if (id === null) {
      closePreview();
      return;
    }
    const show = () => {
      hoverTimer.current = undefined;
      openedByHover.current = true;
      setPreviewId(id);
    };
    // Delay only the first image. Once open, follow the mouse as it browses the list.
    if (preview) {
      show();
    } else if (hoverTimer.current === undefined) {
      hoverTimer.current = setTimeout(show, 250);
    }
  };
  const stepPreview = (delta: number) => {
    const next = images[index + delta];
    if (!next) return;
    selectPreview(next.id);
  };
  useImperativeHandle(escapeHandler, () => (event) => {
    cancelHover();
    if (isImeComposing(event)) {
      event.preventDefault();
    } else if (preview) {
      event.preventDefault();
      closePreview();
    }
  });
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
    // A row's preview and download buttons move as the row.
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
      onKeyDownCapture={() => {
        cancelHover();
        openedByHover.current = false;
      }}
      onFocusCapture={cancelHover}
      onPointerLeave={(event) => {
        if (
          event.pointerType === "mouse" &&
          openedByHover.current &&
          !previewPanel.current?.contains(document.activeElement)
        ) {
          selectPreview(null);
        }
      }}
      className={cn(
        "flex w-80 max-w-[calc(100vw-1rem)] max-h-(--radix-popover-content-available-height) flex-col overflow-y-auto",
        preview &&
          "sm:w-(--chat-files-expanded-width) sm:flex-row-reverse sm:items-stretch",
      )}
    >
      <div
        className={cn(
          "flex min-h-0 w-full min-w-0 flex-col p-2 sm:w-80 sm:max-w-full",
          preview && "sm:shrink-0",
        )}
      >
        <div className="flex items-center justify-between gap-2 px-1 pb-2">
          <p className="min-w-0 truncate text-ui-13 font-medium">
            {t("chatFiles.title")}
          </p>
          <button
            type="button"
            className="flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md px-1.5 py-1 text-xs text-muted-foreground hover:bg-accent focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none"
            onClick={toggleOrder}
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
            ref={search}
            type="search"
            dir="auto"
            value={query}
            onChange={(event) => {
              selectPreview(null);
              setQuery(event.target.value);
            }}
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
            className="h-8 w-full min-w-0 bg-transparent text-ui-13 outline-none [&::-webkit-search-cancel-button]:hidden"
          />
        </label>
        <div
          ref={list}
          onScroll={cancelHover}
          onKeyDown={navigateRows}
          className={cn(
            "mt-1 min-h-0 max-h-80 overflow-y-auto overscroll-contain [@media(hover:hover)]:has-[li:hover]:[--chat-file-selection:transparent]",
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
                <h3 className="px-3 py-1.5 text-xs font-medium text-muted-foreground">
                  {promptId === null ? (
                    label
                  ) : (
                    <button
                      type="button"
                      aria-description={t("chatFiles.showInChat")}
                      onClick={() => onJump(promptId)}
                      className="flex max-w-full items-center gap-2 rounded-sm text-start hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none"
                    >
                      <HugeiconsIcon
                        icon={BubbleChatIcon}
                        className="size-3.5 shrink-0"
                      />
                      <span dir="auto" className="truncate">
                        {label}
                      </span>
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
          className="min-h-0 min-w-0 border-t sm:relative sm:flex-1 sm:border-t-0 sm:border-e"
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
    </div>
  );
}

export function ChatFilesMenu() {
  const t = useT();
  const files = useChatFiles((state) => state.files);
  const [open, setOpen] = useState(false);
  // A new key per open resets search and preview without cutting the close animation.
  const [openCount, setOpenCount] = useState(0);
  const [newestFirst, setNewestFirst] = useState(true);
  const openedByTouch = useRef(false);
  const search = useRef<HTMLInputElement>(null);
  const escapeHandler = useRef<((event: KeyboardEvent) => void) | null>(null);
  if (files.length === 0) {
    // Closed while empty, so the chat's next file does not pop the menu open.
    if (open) {
      setOpen(false);
    }
    return null;
  }
  const jump: JumpToMessage = (messageId, findTarget) => {
    setOpen(false);
    requestJumpToMessage(messageId, findTarget);
  };
  const title = t("chatFiles.title");
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (next) {
          setOpenCount((count) => count + 1);
        }
      }}
    >
      <Tooltip>
        <TooltipPrimitive.Trigger asChild={true}>
          <PopoverTrigger asChild={true}>
            <button
              type="button"
              className={CHAT_MENU_TRIGGER}
              aria-label={title}
              onClick={(event) => {
                openedByTouch.current = isTouchClick(event);
              }}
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
      <PopoverContent
        key={openCount}
        align="end"
        sideOffset={6}
        // A side gutter shifts the list when the preview widens the popover.
        collisionPadding={{ top: 16, bottom: 16 }}
        aria-label={title}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          // On a phone the search field would raise the keyboard over the list.
          if (!openedByTouch.current) {
            search.current?.focus();
          }
        }}
        onEscapeKeyDown={(event) => escapeHandler.current?.(event)}
        // Only animate opening and closing. A width transition slides rows under the mouse.
        className="chat-files-popover w-fit max-w-[calc(100vw-1rem)] gap-0 overflow-hidden p-0 transition-none sm:ms-auto sm:pointer-events-auto"
      >
        <ChatFilesContents
          files={files}
          onJump={jump}
          newestFirst={newestFirst}
          toggleOrder={() => setNewestFirst((value) => !value)}
          search={search}
          escapeHandler={escapeHandler}
          open={open}
        />
      </PopoverContent>
    </Popover>
  );
}
