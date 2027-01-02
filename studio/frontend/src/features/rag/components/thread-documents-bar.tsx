// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  createContext,
  type ReactElement,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Attachment01Icon,
  PlusSignIcon,
  Cancel01Icon,
} from "@hugeicons/core-free-icons";
import { Folder02Icon, FolderAttachmentIcon } from "@/lib/folder-icons";
import { FileSearchIcon } from "@/lib/hugeicons-derived";
import {
  AttachmentKindIcon,
  CARD_EDGE,
  CARD_SIZE,
  CARD_SLOT,
  CARD_SURFACE,
  FileCardBody,
} from "@/components/assistant-ui/attachment";
import {
  type AttachmentPreview,
  AttachmentCardPreview,
  attachmentPreview,
} from "@/components/assistant-ui/attachment-card-preview";
import { Spinner } from "@/components/ui/spinner";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { Tick02Icon } from "@/lib/tick-icon";
import {
  ChevronDownStandardIcon,
  ChevronUpStandardIcon,
} from "@/lib/chevron-icons";
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
import { useAui, useAuiState } from "@assistant-ui/react";
import { cn } from "@/lib/utils";
import {
  PENDING_CHAT_ATTACHMENT_KEY,
  readPendingAttachmentTargetClaim,
  useChatRuntimeStore,
} from "@/features/chat/stores/chat-runtime-store";
import { useRagToolDisabled } from "@/features/chat/hooks/use-rag-tool-disabled";
import { pickedKbIds } from "@/features/chat/utils/rag-source";
import type { ProjectAttachmentTarget } from "@/features/chat/utils/project-attachment-target";
import {
  chatHistoryClearBoundary,
  ChatThreadDeletedError,
  ensureStoredChatThread,
  getStoredChatThread,
  annotationsOfFile,
  attachmentFileKind,
  isPastedTextFile,
  isThreadIncognito,
  setChatUploads,
  subscribeChatHistoryUpdated,
} from "@/features/chat";
import {
  useNativeAttachmentTargetKey,
  useNativeIntentStore,
} from "@/features/native-intents";
import { openFilePicker } from "@/lib/open-file-picker";
import { toast } from "@/lib/toast";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  announceProjectSourcesUpdated,
  invalidateProjectSources,
  listKnowledgeBaseDocuments,
  listKnowledgeBases,
  subscribeKnowledgeBasesChanged,
  listProjectDocuments,
  listThreadDocuments,
} from "../api/rag-api";
import { useRagAvailabilityStore } from "../api/rag-availability";
import { type RagDocument, isLinkedFolderManaged } from "../types/rag";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { STAGE_LABELS } from "./document-status-chip";
import {
  type KnowledgeBaseFocus,
  KnowledgeBaseDialog,
} from "./knowledge-base-dialog";
import {
  RAG_LIBRARY_UPLOAD_ACCEPT,
  SUPPORTED_LIBRARY_SOURCES_HINT,
  isSupportedLibrarySourceName,
} from "./source-drop-policy";
import { RagDocumentTrigger } from "./rag-document-trigger";
import { fetchSourceFile } from "./source-file";
import { EXPIRY_GRACE_MS } from "./staged-source";
import {
  type DocumentFailureHandler,
  type RagUploadItem,
  type TrackedDocument,
  uploadItemFromIntent,
  useRagDocuments,
} from "./use-rag-documents";
import { useSourceDrop } from "./use-source-drop";
import { useUploadQueue } from "./use-upload-queue";
import {
  groupForCards,
  uploadedFolderName,
  useLinkedFolderNames,
} from "./linked-folder-groups";
import { linkedFolderDocumentsSummary, unreadPagesNote } from "./source-folder-copy";

function useKnowledgeBaseNames(kbIds: string): string[] {
  // Keyed by id: a drop during a switch must not name one KB and add to another.
  const [known, setKnown] = useState<{ kbIds: string; names: string[] } | null>(
    null,
  );
  useEffect(() => {
    if (!kbIds) return;
    let cancelled = false;
    let latest = 0;
    const load = () => {
      const request = ++latest;
      listKnowledgeBases()
        .then((rows) => {
          if (cancelled || request !== latest) return;
          const names = kbIds
            .split(" ")
            .flatMap((id) => rows.find((kb) => kb.id === id)?.name ?? []);
          setKnown({ kbIds, names });
        })
        .catch(() => {
          // A failed refetch says nothing about the KB.
        });
    };
    load();
    const unsubscribe = subscribeKnowledgeBasesChanged(load);
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [kbIds]);
  return known?.kbIds === kbIds ? known.names : NO_NAMES;
}
const NO_NAMES: string[] = [];

function KnowledgeBaseIndexingWatch({
  kbId,
  onChange,
  onFailed,
}: {
  kbId: string;
  onChange: (kbId: string, active: boolean) => void;
  onFailed?: DocumentFailureHandler;
}) {
  const lister = useCallback(() => listKnowledgeBaseDocuments(kbId), [kbId]);
  const { hasIndexing, loading } = useRagDocuments({ type: "kb", kbId }, lister, { onFailed });
  const active = hasIndexing || loading;
  useEffect(() => {
    onChange(kbId, active);
  }, [kbId, active, onChange]);
  useEffect(() => () => onChange(kbId, false), [kbId, onChange]);
  return null;
}

/** The thread id can precede its row write, and upload_thread_document does not check the thread. */
async function requireStoredThread(threadId: string): Promise<void> {
  if (isThreadIncognito(threadId)) return;
  let stored: Awaited<ReturnType<typeof ensureStoredChatThread>>;
  try {
    stored = await ensureStoredChatThread(threadId);
  } catch (error) {
    // tombstones block indexing; other errors do not prove the thread is gone.
    if (error instanceof ChatThreadDeletedError) {
      throw error;
    }
    return;
  }
  if (!stored) {
    throw new Error(`Thread ${threadId} was not persisted`);
  }
}

const PROJECT_LOOKUP_RETRIES = 3;

/** Read from the chat's row, as activeProjectId is stale mid-navigation; undefined while unresolved. */
function useThreadProjectId(
  threadId: string | null,
): string | null | undefined {
  const activeProjectId = useChatRuntimeStore((s) => s.activeProjectId);
  const [resolved, setResolved] = useState<{
    threadId: string;
    projectId: string | null;
    editedAt: number;
  } | null>(null);

  useEffect(() => {
    if (!threadId || isThreadIncognito(threadId)) {
      return;
    }
    let cancelled = false;
    let announced = false;
    const record = (projectId: string | null, editedAt: number) =>
      setResolved((previous) =>
        previous?.threadId === threadId
        && (previous.editedAt > editedAt
          || (previous.editedAt === editedAt
            && previous.projectId === projectId))
          ? previous
          : { threadId, projectId, editedAt },
      );
    const unsubscribe = subscribeChatHistoryUpdated(({ thread }) => {
      if (!thread || thread.id !== threadId) return;
      announced = true;
      record(thread.projectId ?? null, thread.modifiedAt ?? 0);
    });
    void (async () => {
      // A failed read is not proof of no project; recording it misfiles the next attachment.
      for (let attempt = 0; attempt < PROJECT_LOOKUP_RETRIES; attempt += 1) {
        try {
          const thread = await getStoredChatThread(threadId);
          if (cancelled || announced) return;
          // No row yet: initialize() does not await the write, so use the composer's project.
          const projectId = thread
            ? (thread.projectId ?? null)
            : useChatRuntimeStore.getState().activeProjectId;
          record(projectId, thread?.modifiedAt ?? 0);
          return;
        } catch {
          if (cancelled || announced) return;
          await new Promise((resolve) => setTimeout(resolve, 500 * (attempt + 1)));
          if (cancelled || announced) return;
        }
      }
    })();
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [threadId]);

  if (!threadId) {
    return activeProjectId;
  }
  if (isThreadIncognito(threadId)) {
    return null;
  }
  return resolved?.threadId === threadId ? resolved.projectId : undefined;
}

function isRagIndexable(file: File): boolean {
  if (isPastedTextFile(file) || annotationsOfFile(file)) return false;
  return isSupportedLibrarySourceName(file.name);
}

function isProcessing(doc: TrackedDocument): boolean {
  return doc.status === "pending" || doc.status === "running";
}

function ProjectBadge() {
  return (
    <span
      className="pointer-events-none absolute top-1.5 left-1.5 inline-flex items-center gap-1 rounded-full bg-muted px-1.5 py-0.5 text-ui-10 text-muted-foreground"
      aria-hidden={true}
    >
      <HugeiconsIcon icon={Folder02Icon} strokeWidth={2} className="size-3" />
      Project
    </span>
  );
}

// Inline 16px: the font-scaled size-4 is 15px and sits off centre in the 32px circle.
const HEADER_ICON = { width: 16, height: 16 } as const;

const CompactCardsContext = createContext(false);

let panelThreadItemId: string | null = null;

function HeaderTip({ label, children }: { label: string; children: ReactElement }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>{children}</TooltipTrigger>
      <TooltipContent side="bottom" className="max-w-[calc(260px*var(--ui-space-scale,1))]">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

const PILL =
  "inline-flex h-8 max-w-[calc(14rem*var(--ui-space-scale,1))] items-center gap-1.5 rounded-full px-3 text-ui-13 transition-colors";

function LinkedFolderCard({
  name,
  docs,
  uploaded = false,
  shared = true,
  onRemove,
  renderFile,
}: {
  name: string | undefined;
  docs: TrackedDocument[];
  uploaded?: boolean;
  shared?: boolean;
  onRemove?: () => void;
  renderFile?: (doc: TrackedDocument, path: string) => ReactNode;
}) {
  const compact = useContext(CompactCardsContext);
  const [open, setOpen] = useState(false);
  const indexing = docs.filter(isProcessing).length;
  const label = name ?? "Linked folder";
  const summary = linkedFolderDocumentsSummary(label, docs.length, indexing, uploaded);
  const title = summary.title;
  const spoken = `${uploaded ? "uploaded" : "linked"} folder${shared ? ", shared with the project" : ""}`;
  const removeButton =
    onRemove && indexing === 0 ? (
      <button
        type="button"
        onClick={onRemove}
        aria-label={`Remove folder ${label}`}
        className={cn(
          "relative flex size-5 shrink-0 items-center justify-center rounded-full text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
          !compact && "absolute top-1.5 right-1.5",
        )}
      >
        <HugeiconsIcon icon={Cancel01Icon} className="size-3" />
      </button>
    ) : null;
  const toggle = renderFile ? (
    <button
      type="button"
      aria-expanded={open}
      aria-label={`${open ? "Hide" : "Show"} files in ${label}`}
      onClick={() => setOpen((value) => !value)}
      className="absolute inset-0 cursor-pointer rounded-[inherit] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
    />
  ) : null;
  const chevron = renderFile ? (
    <HugeiconsIcon
      icon={open ? ChevronUpStandardIcon : ChevronDownStandardIcon}
      className="size-3 shrink-0"
    />
  ) : null;
  const files =
    open && renderFile
      ? [...docs]
          .sort((a, b) => a.filename.localeCompare(b.filename))
          .map((doc) => renderFile(doc, doc.filename.slice(label.length + 1)))
      : null;
  if (compact) {
    return (
      <>
        <div
          title={title}
          className={cn("unsloth-files-item unsloth-files-pill relative shrink-0 cursor-default", PILL, CARD_EDGE)}
        >
          {toggle}
          {indexing > 0 ? (
            <Spinner className="size-3.5 shrink-0" />
          ) : (
            <HugeiconsIcon icon={Folder02Icon} strokeWidth={1.75} className="size-4 shrink-0" />
          )}
          <span className="truncate">{label}</span>
          <span className="shrink-0 text-muted-foreground tabular-nums">
            {indexing > 0 ? `${docs.length - indexing}/${docs.length}` : docs.length}
          </span>
          {chevron}
          <span className="sr-only">{spoken}</span>
          {removeButton}
        </div>
        {files}
      </>
    );
  }
  return (
    <>
      <div className={cn("unsloth-files-item relative", CARD_SLOT)}>
        {shared ? <ProjectBadge /> : null}
        <div
          title={title}
          className={cn("relative flex overflow-hidden rounded-[14px]", CARD_SIZE, CARD_EDGE)}
        >
          <FileCardBody
            name={label}
            kind="document"
            icon={
              <HugeiconsIcon
                icon={Folder02Icon}
                strokeWidth={1.75}
                className="size-3.25 shrink-0 text-muted-foreground"
              />
            }
            center={
              <span className="flex flex-col items-center gap-1.5 text-center text-ui-11">
                {indexing > 0 ? (
                  <Spinner className="size-4" />
                ) : (
                  <HugeiconsIcon icon={Folder02Icon} strokeWidth={1.5} className="size-6" />
                )}
                <span className="flex items-center gap-1">
                  {summary.label}
                  {chevron}
                </span>
                <span className="sr-only">{spoken}</span>
              </span>
            }
          />
          {toggle}
        </div>
        {removeButton}
      </div>
      {files}
    </>
  );
}

const MAX_THUMBNAIL_BYTES = 10 * 1024 * 1024;
const THUMBNAIL_CACHE_BYTES = 48 * 1024 * 1024;
// Map insertion order doubles as LRU order.
const thumbnailFiles = new Map<string, Promise<File | null>>();
const thumbnailSizes = new Map<string, number>();
let thumbnailBytes = 0;

function forgetThumbnail(id: string): void {
  thumbnailFiles.delete(id);
  thumbnailBytes -= thumbnailSizes.get(id) ?? 0;
  thumbnailSizes.delete(id);
}

const fetchThumbnailFile = (doc: TrackedDocument) =>
  fetchSourceFile(doc, MAX_THUMBNAIL_BYTES);

function loadThumbnailFile(doc: TrackedDocument): Promise<File | null> {
  const cached = thumbnailFiles.get(doc.id);
  if (cached) {
    thumbnailFiles.delete(doc.id);
    thumbnailFiles.set(doc.id, cached);
    return cached;
  }
  const pending = fetchThumbnailFile(doc).catch(() => null);
  thumbnailFiles.set(doc.id, pending);
  void pending.then((file) => {
    if (thumbnailFiles.get(doc.id) !== pending) return;
    if (file === null) {
      forgetThumbnail(doc.id);
      return;
    }
    thumbnailSizes.set(doc.id, file.size);
    thumbnailBytes += file.size;
    for (const oldest of thumbnailFiles.keys()) {
      if (thumbnailBytes <= THUMBNAIL_CACHE_BYTES || oldest === doc.id) break;
      forgetThumbnail(oldest);
    }
  });
  return pending;
}

type Thumbnail =
  | { kind: "image"; url: string }
  | { kind: "file"; file: File; preview: AttachmentPreview };

function useDocumentThumbnail(
  doc: TrackedDocument,
  enabled: boolean,
  element: HTMLElement | null,
): Thumbnail | null {
  const [visible, setVisible] = useState(false);
  const [thumbnail, setThumbnail] = useState<Thumbnail | null>(null);
  useEffect(() => {
    if (!enabled || !element) return;
    const observer = new IntersectionObserver(
      (entries) => setVisible(entries[entries.length - 1].isIntersecting),
      { rootMargin: "200px" },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [enabled, element]);
  useEffect(() => {
    if (!enabled || !visible) {
      setThumbnail(null);
      return;
    }
    let cancelled = false;
    let objectUrl: string | null = null;
    void loadThumbnailFile(doc).then((file) => {
      if (cancelled || !file) return;
      const kind = attachmentFileKind(file.name, file.type);
      if (kind === "image") {
        // An <img> renders an SVG only with its type; it never runs the SVG's scripts.
        const svg = /\.svg$/i.test(file.name) && !file.type;
        objectUrl = URL.createObjectURL(
          svg ? new Blob([file], { type: "image/svg+xml" }) : file,
        );
        setThumbnail({ kind: "image", url: objectUrl });
        return;
      }
      const preview = attachmentPreview(file, kind);
      if (preview) setThumbnail({ kind: "file", file, preview });
    });
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
    // The id names the stored file; other row fields change with progress frames.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [doc.id, enabled, visible]);
  return enabled ? thumbnail : null;
}

function DocumentCard({
  doc,
  label = doc.filename,
  shared,
  onRemove,
  onRetry,
}: {
  doc: TrackedDocument;
  label?: string;
  shared: boolean;
  onRemove?: () => void;
  onRetry?: () => void;
}) {
  const compact = useContext(CompactCardsContext);
  const kind = attachmentFileKind(doc.filename, undefined);
  const processing = isProcessing(doc);
  const failed = doc.status === "failed";
  const pending = doc.id.startsWith("pending_");
  const percent =
    doc.progress != null
      ? Math.round(doc.progress <= 1 ? doc.progress * 100 : doc.progress)
      : null;
  const stageLabel = (doc.stage && STAGE_LABELS[doc.stage]) || "Indexing";
  const center = processing ? (
    <span className="flex flex-col items-center gap-1.5 text-center text-ui-11">
      <Spinner className="size-4" />
      <span className="line-clamp-2">
        {stageLabel}
        {percent != null ? ` ${percent}%` : null}
      </span>
    </span>
  ) : failed ? (
    <span className="line-clamp-3 text-center text-ui-11 text-destructive">
      Couldn't index
    </span>
  ) : (
    <AttachmentKindIcon kind={kind} className="size-6" />
  );
  const ready = doc.status === "completed" && !pending;
  const [slot, setSlot] = useState<HTMLDivElement | null>(null);
  const thumbnail = useDocumentThumbnail(doc, ready && !compact, slot);
  const canOpen = ready;
  const preview =
    thumbnail?.kind === "image" ? (
      <img
        src={thumbnail.url}
        alt=""
        className="h-full w-full object-cover"
      />
    ) : thumbnail?.kind === "file" ? (
      <AttachmentCardPreview
        file={thumbnail.file}
        preview={thumbnail.preview}
        fallback={
          <span className="flex h-full items-center justify-center">
            <AttachmentKindIcon kind={kind} className="size-6" />
          </span>
        }
      />
    ) : undefined;
  const removable = onRemove && !processing;
  const buttonProps = {
    type: "button",
    disabled: !canOpen,
    title:
      doc.error ??
      (doc.unreadPages?.length
        ? `${doc.filename}: ${unreadPagesNote(doc.unreadPages)}`
        : null) ??
      (shared
        ? `${doc.filename}: shared with every chat in this project`
        : doc.filename),
    "aria-label": [
      canOpen ? `Preview ${doc.filename}` : doc.filename,
      processing ? `${stageLabel}${percent != null ? ` ${percent}%` : ""}` : null,
      failed ? "couldn't index" : null,
      shared ? "shared with the project" : null,
    ]
      .filter(Boolean)
      .join(", "),
  } as const;
  const removeButton = removable ? (
    <button
      type="button"
      onClick={onRemove}
      aria-label={`Remove ${doc.filename}`}
      className={cn(
        "absolute flex size-5 items-center justify-center rounded-full bg-white text-black opacity-0 shadow-sm ring-1 ring-black/15 dark:bg-black dark:text-white dark:ring-white/20 transition-opacity focus-visible:opacity-100 group-hover/attachment-card:opacity-100 group-focus-within/attachment-card:opacity-100 [@media(pointer:coarse)]:opacity-100",
        compact ? "top-1/2 right-1.5 -translate-y-1/2" : "top-1.5 right-1.5",
      )}
    >
      <HugeiconsIcon icon={Cancel01Icon} className="stroke-[2.5px]" style={{ width: 12, height: 12 }} />
    </button>
  ) : null;
  const wrapDialog = (trigger: ReactElement) =>
    ready ? (
      <RagDocumentTrigger documentId={doc.id} filename={doc.filename}>
        {trigger}
      </RagDocumentTrigger>
    ) : (
      trigger
    );
  if (compact) {
    return (
      <div ref={setSlot} className="unsloth-files-item unsloth-files-pill-item flex shrink-0 items-center gap-1">
        <div className="group/attachment-card relative flex min-w-0">
          {wrapDialog(
            <button
              {...buttonProps}
              className={cn(
                "unsloth-files-pill",
                PILL,
                "text-left disabled:cursor-default",
                CARD_EDGE,
                canOpen && CARD_SURFACE,
                canOpen && "cursor-pointer",
                failed && "border-destructive/40 text-destructive",
              )}
            >
              {processing ? (
                <Spinner className="size-3.5 shrink-0" />
              ) : (
                <AttachmentKindIcon kind={kind} className="size-4 shrink-0" />
              )}
              <span
                className={cn(
                  "truncate",
                  removable &&
                    "group-hover/attachment-card:[mask-image:linear-gradient(to_left,transparent_1.25rem,black_2.5rem)] group-focus-within/attachment-card:[mask-image:linear-gradient(to_left,transparent_1.25rem,black_2.5rem)]",
                )}
              >
                {label}
              </span>
              {processing && percent != null ? (
                <span className="shrink-0 text-muted-foreground tabular-nums">{percent}%</span>
              ) : null}
              {shared ? (
                <HugeiconsIcon
                  icon={Folder02Icon}
                  strokeWidth={2}
                  className="size-3 shrink-0 text-muted-foreground"
                  aria-hidden={true}
                />
              ) : null}
            </button>,
          )}
          {removeButton}
        </div>
        {failed && onRetry ? (
          <button
            type="button"
            onClick={onRetry}
            aria-label={`Retry ${doc.filename}`}
            className="unsloth-files-panel-action h-8 px-3 text-ui-12"
          >
            Retry
          </button>
        ) : null}
      </div>
    );
  }
  const card = (
      <button
        {...buttonProps}
        className={cn(
          "flex overflow-hidden rounded-[14px] text-left transition-colors disabled:cursor-default",
          CARD_SIZE,
          CARD_EDGE,
          canOpen && CARD_SURFACE,
          canOpen && "cursor-pointer",
          failed && "border-destructive/40",
        )}
      >
        <FileCardBody
          name={label}
          kind={kind}
          center={center}
          preview={preview}
        />
      </button>
  );
  return (
    <div
      ref={setSlot}
      className={cn(
        "unsloth-files-item group/attachment-card relative",
        CARD_SLOT,
      )}
    >
      {wrapDialog(card)}
      {shared ? <ProjectBadge /> : null}
      {failed && onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          aria-label={`Retry ${doc.filename}`}
          className="absolute bottom-9 left-1/2 -translate-x-1/2 rounded-full bg-foreground px-2.5 py-0.5 text-ui-11 text-background shadow-sm"
        >
          Retry
        </button>
      ) : null}
      {removeButton}
    </div>
  );
}

function AddFilesCard({
  disabled,
  onClick,
}: {
  disabled: boolean;
  onClick: () => void;
}) {
  const compact = useContext(CompactCardsContext);
  if (compact) {
    return null;
  }
  return (
    <div className={CARD_SLOT}>
      <button
        type="button"
        disabled={disabled}
        onClick={onClick}
        className={cn(
          "unsloth-files-add-card flex flex-col items-center justify-center gap-1.5 rounded-[14px] border border-dashed border-[color-mix(in_oklab,var(--foreground)_calc(20%*var(--contrast-edge-gain,1)),transparent)] text-ui-12 text-muted-foreground transition-colors hover:border-[color-mix(in_oklab,var(--foreground)_calc(35%*var(--contrast-edge-gain,1)),transparent)] hover:text-foreground",
          CARD_SIZE,
        )}
      >
        <HugeiconsIcon icon={PlusSignIcon} className="size-5 stroke-[1.5px]" />
        Add files
      </button>
    </div>
  );
}

function ChatFilesPanel({
  icon,
  title,
  titleSuffix,
  note,
  headerControls,
  onClose,
  closeLabel,
  onDropItems,
  dropDisabledReason,
  info,
  count,
  children,
}: {
  icon: typeof Folder02Icon;
  title: string;
  titleSuffix?: string;
  info?: string;
  count?: string;
  note?: ReactNode;
  headerControls?: ReactNode;
  onClose?: () => void;
  closeLabel?: string;
  /** Unset, drops fall through to the composer. */
  onDropItems?: (items: RagUploadItem[]) => void;
  dropDisabledReason?: string;
  children?: ReactNode;
}) {
  const collapsed = useChatPreferencesStore((s) => s.filesPanelCollapsed);
  const setCollapsed = useChatPreferencesStore((s) => s.setFilesPanelCollapsed);
  const [showAll, setShowAll] = useState(false);
  const compact = collapsed || showAll;
  const stripRef = useRef<HTMLDivElement>(null);
  const [overflowing, setOverflowing] = useState(false);
  const measure = useCallback(() => {
    const el = stripRef.current;
    if (!el) return;
    setOverflowing(el.scrollWidth - el.clientWidth > 1);
  }, []);
  useLayoutEffect(() => {
    const el = stripRef.current;
    if (!el) return;
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    // Adding cards or swapping them for pills does not resize the strip.
    const mutations = new MutationObserver(measure);
    mutations.observe(el, { childList: true, subtree: true });
    return () => {
      observer.disconnect();
      mutations.disconnect();
    };
  }, [measure]);
  // The page handler skips prevented drops; the desktop window handler skips registered targets.
  const ignoreDrop = useCallback(() => {}, []);
  const { dragging, dropProps, nativeDropTarget } = useSourceDrop({
    onItems: onDropItems ?? ignoreDrop,
    disabledReason: dropDisabledReason,
    allowMedia: true,
  });
  const acceptsDrop = Boolean(onDropItems);
  const heading = (
    <h2 className="min-w-0 truncate text-ui-14 font-medium text-foreground">
      {title}
      {titleSuffix ? (
        <span className="font-normal text-muted-foreground"> {titleSuffix}</span>
      ) : null}
    </h2>
  );
  return (
    <section
      ref={acceptsDrop ? nativeDropTarget : undefined}
      aria-label={title}
      className="unsloth-files-panel"
      data-collapsed={children && compact ? "true" : undefined}
      data-dragging={acceptsDrop && dragging ? "true" : undefined}
      {...(acceptsDrop ? dropProps : {})}
    >
      {acceptsDrop ? (
        <div className="unsloth-files-panel-drop-overlay" aria-hidden={true}>
          <HugeiconsIcon icon={PlusSignIcon} className="size-5" />
          Drop to chat with these files
        </div>
      ) : null}
      <div className="flex min-h-8 items-center gap-2 pl-1">
        <HugeiconsIcon
          icon={icon}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        {heading}
        {count && info ? (
          <Tooltip delayDuration={300} disableHoverableContent={true}>
            <TooltipTrigger asChild={true}>
              <span
                // biome-ignore lint/a11y/noNoninteractiveTabindex: focus opens the tooltip for keyboard users.
                tabIndex={0}
                aria-label={`${count}. ${info}`}
                className="unsloth-files-panel-count cursor-default focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                {count}
              </span>
            </TooltipTrigger>
            <TooltipContent className="max-w-[calc(300px*var(--ui-space-scale,1))] text-ui-11 leading-snug">
              {info}
            </TooltipContent>
          </Tooltip>
        ) : count ? (
          <span className="unsloth-files-panel-count">{count}</span>
        ) : null}
        {note}
        <div className="ml-auto flex shrink-0 items-center gap-1">
          {headerControls}
          {children ? (
            <HeaderTip label={compact ? "Expand files" : "Collapse files"}>
              <button
                type="button"
                className="unsloth-files-panel-icon-btn ml-3"
                onClick={() => {
                  setCollapsed(!compact);
                  setShowAll(false);
                }}
                aria-expanded={!compact}
                aria-label={compact ? "Expand files" : "Collapse files"}
              >
                <HugeiconsIcon
                  icon={compact ? ChevronUpStandardIcon : ChevronDownStandardIcon}
                  strokeWidth={1.75}
                  style={HEADER_ICON}
                />
              </button>
            </HeaderTip>
          ) : null}
          {onClose ? (
            <HeaderTip label={closeLabel ?? "Close"}>
              <button
                type="button"
                className="unsloth-files-panel-icon-btn"
                onClick={onClose}
                aria-label={closeLabel ?? "Close"}
              >
                <HugeiconsIcon icon={Cancel01Icon} style={HEADER_ICON} />
              </button>
            </HeaderTip>
          ) : null}
        </div>
      </div>
      {children ? (
        <div className="unsloth-files-panel-row" data-show-all={showAll ? "true" : undefined}>
          <div
            ref={stripRef}
            className="unsloth-files-panel-strip"
            data-show-all={showAll ? "true" : undefined}
          >
            <CompactCardsContext.Provider value={compact}>
              {children}
            </CompactCardsContext.Provider>
            {showAll ? (
              <button
                type="button"
                className="unsloth-files-panel-action"
                aria-expanded={true}
                onClick={() => setShowAll(false)}
              >
                Show less
              </button>
            ) : null}
          </div>
          {overflowing && !showAll ? (
            <button
              type="button"
              className="unsloth-files-panel-show-all"
              aria-expanded={false}
              onClick={() => setShowAll(true)}
            >
              Show all
            </button>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

const ATTACHMENT_TARGETS: {
  value: ProjectAttachmentTarget;
  icon: typeof Folder02Icon;
  title: string;
  description: string;
}[] = [
  {
    value: "project",
    icon: Folder02Icon,
    title: "The project",
    description: "Every chat in this project can use them",
  },
  {
    value: "thread",
    icon: Attachment01Icon,
    title: "This chat only",
    description: "Other chats in the project won't see them",
  },
];

function AttachmentTargetMenu({
  disabled,
  sharesWithProject,
  onSelect,
}: {
  disabled: boolean;
  sharesWithProject: boolean;
  onSelect: (target: ProjectAttachmentTarget) => void;
}) {
  const current = sharesWithProject ? "project" : "thread";
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          disabled={disabled}
          aria-label="Choose where attached files go"
          title="Choose where attached files go"
          className="composer-pill-btn attachment-target-pill shrink-0 gap-1 !text-foreground/70 pl-3 pr-1.5"
        >
          <span className="text-ui-12">
            {sharesWithProject ? "Project" : "This chat"}
          </span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={1.5}
            className="composer-pill-caret size-[calc(14px*var(--ui-space-scale,1))]"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="unsloth-plus-menu w-[calc(328px*var(--ui-space-scale,1))]"
      >
        <DropdownMenuLabel>New files go to</DropdownMenuLabel>
        {ATTACHMENT_TARGETS.map((target) => (
          <DropdownMenuItem
            key={target.value}
            onSelect={() => onSelect(target.value)}
            className="items-start"
          >
            <span className="flex h-[1lh] shrink-0 items-center">
              <HugeiconsIcon
                icon={target.icon}
                strokeWidth={1.75}
                className="size-icon"
              />
            </span>
            <span className="flex min-w-0 flex-1 flex-col gap-0.5">
              <span>{target.title}</span>
              <span className="text-ui-12 leading-snug text-muted-foreground">
                {target.description}
              </span>
            </span>
            <HugeiconsIcon
              icon={Tick02Icon}
              strokeWidth={2}
              className={cn(
                "unsloth-tick shrink-0 self-center",
                current !== target.value && "opacity-0",
              )}
            />
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function ThreadDocumentsBar({
  threadId,
  besideProjectId,
  besideThreadId = null,
  onIndexingChange,
  onDocumentFailed,
}: {
  threadId: string | null;
  besideProjectId?: string | null;
  besideThreadId?: string | null;
  onIndexingChange?: (active: boolean) => void;
  onDocumentFailed?: DocumentFailureHandler;
}) {
  const ragEnabled = useChatRuntimeStore((s) => s.ragEnabled);
  const ragSource = useChatRuntimeStore((s) => s.ragSource);
  const setRagSource = useChatRuntimeStore((s) => s.setRagSource);
  const setRagEnabled = useChatRuntimeStore((s) => s.setRagEnabled);
  const ragPanelHidden = useChatRuntimeStore((s) => s.ragPanelHidden);
  const setRagPanelHidden = useChatRuntimeStore((s) => s.setRagPanelHidden);
  const ragToolDisabled = useRagToolDisabled();
  const projectAttachmentDefault = useChatRuntimeStore(
    (s) => s.projectAttachmentTarget,
  );
  const projectAttachmentTargetByThread = useChatRuntimeStore(
    (s) => s.projectAttachmentTargetByThread,
  );
  const setThreadProjectAttachmentTarget = useChatRuntimeStore(
    (s) => s.setThreadProjectAttachmentTarget,
  );
  const aui = useAui();

  const [materializedId, setMaterializedId] = useState<string | null>(null);
  const effectiveThreadId = threadId ?? materializedId;
  const initPromiseRef = useRef<Promise<string> | null>(null);
  const initGenerationRef = useRef(0);
  const hadThreadIdRef = useRef(threadId !== null);
  useEffect(() => {
    const hadThreadId = hadThreadIdRef.current;
    hadThreadIdRef.current = threadId !== null;
    if (!threadId) {
      return;
    }
    // A plain send creates the chat too; adopt the pending attachment target, or the next chat inherits it.
    if (!hadThreadId) {
      useChatRuntimeStore.getState().adoptPendingProjectAttachmentTarget(threadId);
    }
    setMaterializedId(null);
    initGenerationRef.current += 1;
    initPromiseRef.current = null;
  }, [threadId]);

  useEffect(
    () => () =>
      useChatRuntimeStore.getState().clearPendingProjectAttachmentTarget(),
    [],
  );

  const ownProjectId = useThreadProjectId(effectiveThreadId);
  const threadProjectId = besideProjectId === undefined ? ownProjectId : besideProjectId;
  const projectUnresolved = threadProjectId === undefined;
  const ragUnavailable = useRagAvailabilityStore((s) => s.isUnavailable());
  // Retrieval keeps the project beside a KB (#9485), so watch it for indexing even then.
  const watchedProjectId = ragUnavailable ? null : (threadProjectId ?? null);
  const projectId =
    ragEnabled && ragSource.type === "kb" ? null : watchedProjectId;
  const projectAttachmentTarget =
    projectAttachmentTargetByThread[
      effectiveThreadId ?? PENDING_CHAT_ATTACHMENT_KEY
    ] ?? projectAttachmentDefault;
  const sharesWithProject =
    projectId !== null && projectAttachmentTarget === "project";

  const lister = useCallback(
    () =>
      effectiveThreadId
        ? listThreadDocuments(effectiveThreadId)
        : Promise.resolve([]),
    [effectiveThreadId],
  );
  const {
    documents,
    uploading,
    hasIndexing: threadIndexing,
    loading: threadListLoading,
    upload,
    remove,
    removeMany,
    retry,
    canRetry,
  } = useRagDocuments(
    effectiveThreadId && ragEnabled && ragSource.type === "thread"
      ? {
          type: "thread",
          threadId: effectiveThreadId,
          // A retry uploads under this scope.
          temporary: isThreadIncognito(effectiveThreadId),
        }
      : null,
    lister,
    { onFailed: onDocumentFailed },
  );

  const besideLister = useCallback(
    () => (besideThreadId ? listThreadDocuments(besideThreadId) : Promise.resolve([])),
    [besideThreadId],
  );
  const {
    documents: besideDocuments,
    hasIndexing: besideIndexing,
    loading: besideListLoading,
  } = useRagDocuments(
    besideThreadId && ragEnabled && ragSource.type === "thread"
      ? { type: "thread", threadId: besideThreadId }
      : null,
    besideLister,
    { onFailed: onDocumentFailed },
  );

  const projectLister = useCallback(
    () =>
      watchedProjectId
        ? listProjectDocuments(watchedProjectId)
        : Promise.resolve([]),
    [watchedProjectId],
  );
  const {
    documents: projectDocuments,
    uploading: projectUploading,
    hasIndexing: projectIndexing,
    loading: projectListLoading,
    upload: uploadToProject,
    remove: removeFromProject,
    retry: retryProject,
    canRetry: canRetryProject,
  } = useRagDocuments(
    watchedProjectId ? { type: "project", projectId: watchedProjectId } : null,
    projectLister,
    { onFailed: onDocumentFailed },
  );

  const kbIds = useMemo(
    () => (ragEnabled ? pickedKbIds(ragSource) : []),
    [ragEnabled, ragSource],
  );
  const watchedKbId = ragUnavailable ? null : (kbIds[0] ?? null);
  const [busyKbs, setBusyKbs] = useState<string[]>([]);
  const noteKbIndexing = useCallback((kbId: string, active: boolean) => {
    setBusyKbs((busy) =>
      busy.includes(kbId) === active
        ? busy
        : active
          ? [...busy, kbId]
          : busy.filter((id) => id !== kbId),
    );
  }, []);
  const kbLister = useCallback(
    () =>
      watchedKbId
        ? listKnowledgeBaseDocuments(watchedKbId)
        : Promise.resolve([]),
    [watchedKbId],
  );
  const { hasIndexing: kbIndexing, loading: kbListLoading } = useRagDocuments(
    watchedKbId ? { type: "kb", kbId: watchedKbId } : null,
    kbLister,
    { onFailed: onDocumentFailed },
  );

  // Hold queued sends while any scope is indexing or on its first list.
  const hasIndexing =
    threadIndexing ||
    threadListLoading ||
    projectIndexing ||
    projectListLoading ||
    kbIndexing ||
    kbListLoading ||
    busyKbs.length > 0 ||
    besideIndexing ||
    besideListLoading;
  useEffect(() => {
    onIndexingChange?.(hasIndexing);
  }, [hasIndexing, onIndexingChange]);
  useEffect(() => () => onIndexingChange?.(false), [onIndexingChange]);

  const ensureThreadId = useCallback((): Promise<string> => {
    // Mid-navigation, initializing for another item's id would attach to the wrong chat.
    const currentItem = aui.threadListItem().getState();
    if (
      effectiveThreadId &&
      (currentItem.remoteId || currentItem.id !== effectiveThreadId)
    ) {
      return requireStoredThread(effectiveThreadId).then(
        () => effectiveThreadId,
      );
    }
    const current = initPromiseRef.current;
    if (current) {
      return current;
    }
    const clearGeneration = chatHistoryClearBoundary.capture();
    const generation = ++initGenerationRef.current;
    // Taken before the await: this composer can be abandoned while it runs.
    const claim = readPendingAttachmentTargetClaim();
    const pending = aui
      .threadListItem()
      .initialize()
      .then(async ({ remoteId }) => {
        await requireStoredThread(remoteId);
        useChatRuntimeStore
          .getState()
          .adoptPendingProjectAttachmentTarget(remoteId, claim);
        // A history clear during the row write is deleting this thread.
        if (chatHistoryClearBoundary.capture() !== clearGeneration) {
          throw new Error("Chat history was cleared");
        }
        if (initGenerationRef.current === generation) {
          setMaterializedId(remoteId);
        }
        return remoteId;
      });
    initPromiseRef.current = pending;
    const clear = () => {
      if (initPromiseRef.current === pending) {
        initPromiseRef.current = null;
      }
    };
    pending.then(clear, clear);
    return pending;
  }, [aui, effectiveThreadId]);

  const attach = useCallback(
    (items: Parameters<typeof upload>[0]) => {
      if (sharesWithProject && projectId) {
        invalidateProjectSources(projectId);
        // Explicit scope: a desktop drop enables RAG and attaches in the same tick.
        void uploadToProject(items, { type: "project", projectId }).finally(() =>
          announceProjectSourcesUpdated(projectId),
        );
        return;
      }
      void upload(items, async () => {
        const threadId = await ensureThreadId();
        return {
          type: "thread",
          threadId,
          ...(isThreadIncognito(threadId) ? { temporary: true } : {}),
        };
      });
    },
    [ensureThreadId, projectId, sharesWithProject, upload, uploadToProject],
  );

  // The list item id is stable while a new chat materializes.
  const threadItemId = useAuiState(({ threadListItem }) => threadListItem.id);
  // Tracked outside the component: the first send remounts this bar in the same chat.
  useEffect(() => {
    if (panelThreadItemId !== null && panelThreadItemId !== threadItemId) {
      useChatRuntimeStore.getState().setRagPanelHidden(false);
    }
    panelThreadItemId = threadItemId;
  }, [threadItemId]);
  const { enqueue: queueAttach, queued } = useUploadQueue<RagUploadItem>(
    attach,
    uploading || projectUploading,
    `${threadItemId}:${projectId ?? ""}`,
  );
  const uploads = queued > 0 ? "queued" : uploading || projectUploading ? "uploading" : null;
  useEffect(() => setChatUploads(threadItemId, uploads), [threadItemId, uploads]);
  useEffect(() => () => setChatUploads(threadItemId, null), [threadItemId]);

  const attachIndexable = useCallback(
    (files: File[]) => {
      const indexable = files.filter(isRagIndexable);
      const skipped = files.length - indexable.length;
      if (skipped > 0) {
        toast.error(
          skipped === 1
            ? `"${files.find((file) => !isRagIndexable(file))?.name}" can't be searched`
            : `${skipped} files can't be searched`,
          { description: SUPPORTED_LIBRARY_SOURCES_HINT },
        );
      }
      if (indexable.length > 0) {
        queueAttach(indexable.map((file) => ({ kind: "file" as const, file })));
      }
    },
    [queueAttach],
  );
  const pickFiles = useCallback(() => {
    openFilePicker(RAG_LIBRARY_UPLOAD_ACCEPT, attachIndexable);
  }, [attachIndexable]);

  const nativeAttachmentTargetKey = useNativeAttachmentTargetKey();
  const [kbDialogFocus, setKbDialogFocus] = useState<KnowledgeBaseFocus | null>(
    null,
  );
  const kbChipRef = useRef<HTMLButtonElement>(null);
  // The toaster outlives this bar; an "Add" after unmount would open nothing.
  const kbDropOffersRef = useRef(new Set<string | number>());
  useEffect(() => {
    const offers = kbDropOffersRef.current;
    return () => {
      for (const id of offers) toast.dismiss(id);
      offers.clear();
    };
  }, []);
  const kbNames = useKnowledgeBaseNames(kbIds.join(" "));
  const hasPendingAttachments = useNativeIntentStore((s) =>
    Boolean(
      nativeAttachmentTargetKey &&
        (s.pendingAttachments[nativeAttachmentTargetKey]?.length ?? 0) > 0,
    ),
  );
  useEffect(() => {
    if (!hasPendingAttachments || !nativeAttachmentTargetKey) {
      return;
    }
    if (projectUnresolved) {
      return;
    }
    const store = useNativeIntentStore.getState();
    const intents = store.takeAttachments(nativeAttachmentTargetKey);
    if (intents.length === 0) {
      return;
    }
    if (kbIds.length > 0) {
      const kbId = kbIds.length === 1 ? (kbIds[0] ?? null) : null;
      const files =
        intents.length === 1
          ? `"${intents[0].displayLabel}"`
          : `${intents.length} files`;
      const target = !kbId
        ? "one of this chat's knowledge bases"
        : kbNames.length
          ? `"${kbNames[0]}"`
          : "this chat's knowledge base";
      const expiresAt = Math.min(...intents.map((intent) => intent.path.expiresAtMs));
      const offer = toast(`Add ${files} to ${target}?`, {
        description:
          "This chat retrieves from its knowledge bases, not from files dropped in the chat.",
        duration: Number.isFinite(expiresAt)
          ? Math.max(8_000, expiresAt - EXPIRY_GRACE_MS - Date.now())
          : Infinity,
        action: {
          label: "Add",
          onClick: () =>
            setKbDialogFocus({
              kbId,
              uploads: intents.map(uploadItemFromIntent),
            }),
        },
      });
      kbDropOffersRef.current.add(offer);
      return;
    }
    if (!ragEnabled) {
      setRagSource({ type: "thread" });
      setRagEnabled(true);
    }
    attach(intents.map(uploadItemFromIntent));
  }, [
    hasPendingAttachments,
    projectUnresolved,
    nativeAttachmentTargetKey,
    attach,
    ragEnabled,
    kbIds,
    kbNames,
    setRagSource,
    setRagEnabled,
  ]);

  const [removingShared, setRemovingShared] = useState<RagDocument | null>(null);

  const projectGroups = useMemo(
    () => groupForCards(projectDocuments),
    [projectDocuments],
  );
  const folderNames = useLinkedFolderNames(
    projectId,
    projectGroups.folders
      .map(([id]) => id)
      .filter((id) => uploadedFolderName(id) === null)
      .join(","),
  );
  const projectFolderCards = (
    renderFile: (doc: TrackedDocument, path: string) => ReactNode,
  ) =>
    projectGroups.folders.map(([folderId, docs]) => {
      const uploadedName = uploadedFolderName(folderId);
      return (
        <div
          key={`folder:${folderId}`}
          className={cn("contents", ragToolDisabled && "[&>*]:opacity-50")}
        >
          <LinkedFolderCard
            name={uploadedName ?? folderNames.get(folderId)}
            docs={docs}
            uploaded={uploadedName !== null}
            renderFile={uploadedName !== null ? renderFile : undefined}
          />
        </div>
      );
    });
  const chatGroups = useMemo(() => groupForCards(documents), [documents]);
  const fileCount =
    documents.length + besideDocuments.length + (projectId ? projectDocuments.length : 0);
  useEffect(() => {
    useChatRuntimeStore.getState().setRagPanelFileCount(fileCount);
  }, [fileCount]);
  const countSuffix = fileCount === 1 ? "1 file" : `${fileCount} files`;
  // Keep first in every branch's fragment, so a source move or deleting the active KB never remounts the dialog.
  const kbDialog = (
    <KnowledgeBaseDialog
      open={kbDialogFocus !== null}
      onOpenChange={(next) => {
        if (!next) setKbDialogFocus(null);
      }}
      focus={kbDialogFocus}
      onCloseAutoFocus={(event) => {
        const chip = kbChipRef.current;
        if (chip?.isConnected) {
          event.preventDefault();
          chip.focus({ preventScroll: true });
        }
      }}
    />
  );

  if (kbIds.length > 0) {
    const watchers = (ragUnavailable ? [] : kbIds.slice(1)).map((id) => (
      <KnowledgeBaseIndexingWatch
        key={id}
        kbId={id}
        onChange={noteKbIndexing}
        onFailed={onDocumentFailed}
      />
    ));
    if (ragPanelHidden) {
      return (
        <>
          {kbDialog}
          {watchers}
        </>
      );
    }
    return (
      <>
        {kbDialog}
        {watchers}
        {/* Keyed per mode: the strip's observers attach on mount, and this one has no strip. */}
        <ChatFilesPanel
          key="kb"
          icon={FileSearchIcon}
          title={[
            kbIds.length > 1 ? `${kbIds.length} knowledge bases` : "Knowledge base",
            kbNames.join(", "),
          ]
            .filter(Boolean)
            .join(": ")}
          onClose={() => setRagPanelHidden(true)}
          closeLabel="Hide files"
          headerControls={
            <button
              ref={kbChipRef}
              type="button"
              onClick={() =>
                setKbDialogFocus({ kbId: kbIds.length === 1 ? (kbIds[0] ?? null) : null })
              }
              className="unsloth-files-panel-action"
            >
              Manage files
            </button>
          }
        />
      </>
    );
  }
  if (!ragEnabled) {
    const inheritedFile = (doc: TrackedDocument, path?: string) => (
      <div
        key={`inherited:${doc.id}`}
        className={cn("contents", ragToolDisabled && "[&>*]:opacity-50")}
      >
        <DocumentCard doc={doc} label={path} shared={true} />
      </div>
    );
    return (
      <>
        {kbDialog}
        {projectDocuments.length > 0 && !ragPanelHidden ? (
          <ChatFilesPanel
            key="project"
            icon={FolderAttachmentIcon}
            title={ragToolDisabled ? "Project sources not used" : "Project sources"}
            count={countSuffix}
            onClose={() => setRagPanelHidden(true)}
            closeLabel="Hide sources"
            note={
              <span
                className="hidden truncate text-ui-12 text-muted-foreground @[32rem]/files-panel:inline"
                title={
                  ragToolDisabled
                    ? "The selected model can't search documents, so this chat doesn't use its project's sources. Pick a model with tool support to use them."
                    : "This chat retrieves from its project's sources. Manage them in the project's Sources tab."
                }
              >
                {ragToolDisabled
                  ? "The selected model can't search documents"
                  : "This chat retrieves from its project's sources"}
              </span>
            }
          >
            {projectFolderCards(inheritedFile)}
            {projectGroups.loose.map((doc) => inheritedFile(doc))}
          </ChatFilesPanel>
        ) : null}
      </>
    );
  }

  const projectFile = (doc: TrackedDocument, path?: string) => (
    <div
      key={`project:${doc.id}`}
      className={cn("contents", ragToolDisabled && "[&>*]:opacity-50")}
    >
      <DocumentCard
        doc={doc}
        label={path}
        shared={true}
        onRemove={
          isLinkedFolderManaged(doc) ||
          (doc.id.startsWith("pending_") && doc.status !== "failed")
            ? undefined
            : doc.status === "failed"
              ? // Never indexed, so no confirmation is needed.
                () => void removeFromProject(doc.id)
              : () => setRemovingShared(doc)
        }
        onRetry={
          canRetryProject(doc.id)
            ? () => {
                if (projectId) invalidateProjectSources(projectId);
                void retryProject(doc.id).finally(() => {
                  if (projectId) announceProjectSourcesUpdated(projectId);
                });
              }
            : undefined
        }
      />
    </div>
  );
  const chatFile = (doc: TrackedDocument, path?: string) => (
    <div
      key={doc.id}
      className={cn("contents", ragToolDisabled && "[&>*]:opacity-50")}
    >
      <DocumentCard
        doc={doc}
        label={path}
        shared={false}
        onRemove={
          doc.id.startsWith("pending_") && doc.status !== "failed"
            ? undefined
            : () => void remove(doc.id)
        }
        onRetry={canRetry(doc.id) ? () => void retry(doc.id) : undefined}
      />
    </div>
  );
  const busy = projectUnresolved;
  const scopeLocked = busy || uploading || projectUploading || queued > 0;
  // Claim drops while busy, or they fall through and attach to the message.
  const busyReason = busy
    ? "Still loading this chat's project. Try again in a moment."
    : undefined;

  if (ragPanelHidden) {
    return kbDialog;
  }
  return (
    <>
      {kbDialog}
      <ChatFilesPanel
        key="files"
        icon={FileSearchIcon}
        title="Chat with files"
        titleSuffix="(RAG)"
        count={countSuffix}
        info="Add or drop documents, spreadsheets, slides, e-books, email, code, images or videos. The model searches them as you chat and cites what it uses."
        onDropItems={queueAttach}
        dropDisabledReason={busyReason}
        onClose={() => setRagPanelHidden(true)}
        closeLabel="Hide files"
        note={
          ragToolDisabled && fileCount > 0 ? (
            <span
              className="shrink-0 rounded-full bg-muted px-2 py-0.5 text-ui-11 text-muted-foreground"
              title="The selected model can't search documents, so these files aren't used. Pick a model with tool support to use them."
            >
              Not used
            </span>
          ) : null
        }
        headerControls={
          <>
            {projectId ? (
              <AttachmentTargetMenu
                disabled={scopeLocked}
                sharesWithProject={sharesWithProject}
                onSelect={(target) =>
                  setThreadProjectAttachmentTarget(effectiveThreadId, target)
                }
              />
            ) : null}
            <HeaderTip
              label={
                busyReason ??
                (sharesWithProject
                  ? "Add files for retrieval, shared with every chat in this project"
                  : "Add files for retrieval in this chat")
              }
            >
              <button
                type="button"
                disabled={busy}
                onClick={pickFiles}
                className="unsloth-files-panel-action"
              >
                Add files
              </button>
            </HeaderTip>
          </>
        }
      >
        {projectFolderCards(projectFile)}
        {projectGroups.loose.map((doc) => projectFile(doc))}
        {besideDocuments.map((doc) => (
          <div
            key={`beside:${doc.id}`}
            className={cn("contents", ragToolDisabled && "[&>*]:opacity-50")}
          >
            <DocumentCard doc={doc} shared={false} />
          </div>
        ))}
        {chatGroups.folders.map(([folderId, docs]) => (
          <div
            key={`chat-folder:${folderId}`}
            className={cn("contents", ragToolDisabled && "[&>*]:opacity-50")}
          >
            <LinkedFolderCard
              name={uploadedFolderName(folderId) ?? undefined}
              docs={docs}
              uploaded={true}
              shared={false}
              onRemove={() => void removeMany(docs.map((doc) => doc.id))}
              renderFile={chatFile}
            />
          </div>
        ))}
        {chatGroups.loose.map((doc) => chatFile(doc))}
        <AddFilesCard disabled={busy} onClick={pickFiles} />
      </ChatFilesPanel>
      <AlertDialog
        open={removingShared !== null}
        onOpenChange={(open) => {
          if (!open) setRemovingShared(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Remove from project sources</AlertDialogTitle>
            <AlertDialogDescription>
              Remove "{removingShared?.filename}"? Every chat in this project
              loses it, and the file and its indexed content are deleted. This
              cannot be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                const doc = removingShared;
                setRemovingShared(null);
                if (doc) void removeFromProject(doc.id);
              }}
            >
              Remove
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}
