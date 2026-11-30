// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { audioWorkflowTab } from "./workflows";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { TrashIcon } from "@/lib/hugeicons-derived";
import {
  ArchiveIcon,
  Download01Icon,
  ClosedCaptionIcon,
  MoreVerticalIcon,
} from "@hugeicons/core-free-icons";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  CLIPS_HEADER_LINK,
  CLIPS_LIST,
  CLIP_ROW,
  CLIP_ROW_DURATION,
  CLIP_ROW_ICON,
  CLIP_ROW_MENU,
  CLIP_ROW_SELECT,
  CLIP_ROW_TILE,
  ClipsCard,
  ClipsCardEmpty,
} from "./components/clips-card";
import { Copy01Icon } from "@/lib/copy-icon";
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
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { downloadTranscript } from "./transcript-download";
import { copyToClipboard, copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { archiveTranscript, deleteTranscript, listTranscripts } from "./api";
import {
  type ClipSendHandlers,
  ClipSendToMenu,
} from "./components/clip-card";
import { getTranscript } from "./transcribe-api";
import {
  TRANSCRIPT_EXPORT_FORMATS,
  type TranscriptExportFormat,
  needsSavedTimings,
  toTxt,
  transcriptExportFromRecord,
} from "./transcript-export";
import {
  type TranscriptSource,
  formatTimestamp,
} from "./transcript-model";
import type { TranscriptRecord } from "./transcript-stream";

export function TranscriptExportItems({
  timed,
  label,
  onExport,
}: {
  timed: boolean;
  label: (format: TranscriptExportFormat) => ReactNode;
  onExport: (format: TranscriptExportFormat) => void;
}) {
  return TRANSCRIPT_EXPORT_FORMATS.map((format) => {
    const blocked = !timed && (format === "srt" || format === "vtt");
    return (
      <DropdownMenuItem
        key={format}
        disabled={blocked}
        onClick={() => onExport(format)}
      >
        {label(format)}
        {blocked ? (
          <span className="ml-auto pl-3 text-ui-11p5 text-muted-foreground">
            Needs timestamps
          </span>
        ) : null}
      </DropdownMenuItem>
    );
  });
}

async function downloadRecord(
  record: TranscriptRecord,
  format: TranscriptExportFormat,
): Promise<void> {
  let full = record;
  if (needsSavedTimings(format, record)) {
    try {
      full = await getTranscript(record.id);
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not load transcript.",
      );
      return;
    }
  }
  await downloadTranscript(format, transcriptExportFromRecord(full));
}

type CopyLoad = { id: string; text: Promise<string>; ready?: string };

function preloadCopy(record: TranscriptRecord): CopyLoad | null {
  if (!needsSavedTimings("txt", record) || record.segments?.length) return null;
  const load: CopyLoad = {
    id: record.id,
    text: getTranscript(record.id).then((full) =>
      toTxt(transcriptExportFromRecord(full)),
    ),
  };
  load.text.then(
    (text) => {
      load.ready = text;
    },
    () => undefined,
  );
  return load;
}

// Loaded when the menu opens: Safari over plain HTTP can only copy inside the click.
async function copyRecord(
  record: TranscriptRecord,
  load = preloadCopy(record),
): Promise<void> {
  const ok = !load
    ? await copyToClipboard(toTxt(transcriptExportFromRecord(record)))
    : load.ready !== undefined
      ? await copyToClipboard(load.ready)
      : await copyToClipboardFrom(() => load.text);
  if (ok) toast.success("Transcript copied");
  else toast.error("Could not copy transcript.");
}

function recordBadge(record: TranscriptRecord): string | null {
  const speakers = record.speakers?.length ?? 0;
  if (speakers > 0)
    return speakers === 1 ? "1 speaker" : `${speakers} speakers`;
  return (record.segment_count ?? 0) > 0 ? "Timestamps" : null;
}

export type TranscriptSendHandlers = (transcript: {
  text: string;
  source?: TranscriptSource | null;
  duration: number | null;
}) => ClipSendHandlers;

const ROW_MENU_TRIGGER =
  "size-6 rounded-full text-muted-foreground opacity-0 hover:text-foreground group-hover:opacity-100 focus-visible:opacity-100 data-[state=open]:opacity-100 any-pointer-coarse:opacity-100";
const TOP_MENU_TRIGGER =
  "size-[calc(32px*var(--ui-space-scale,1))] shrink-0 rounded-full text-muted-foreground hover:text-foreground";

export function TranscriptGallery({
  active,
  currentId,
  latest,
  onSelect,
  onDelete,
  canSelect,
  autoSelect,
  sendHandlersFor,
  top,
  emptyText,
}: {
  top: (currentMenu: ReactNode) => ReactNode;
  emptyText: string;
  active: boolean;
  autoSelect: boolean;
  currentId: string | null;
  latest: TranscriptRecord | null;
  onSelect: (record: TranscriptRecord) => void;
  onDelete: (ids: string[] | null) => void;
  canSelect: () => boolean;
  sendHandlersFor: TranscriptSendHandlers;
}) {
  const [records, setRecords] = useState<TranscriptRecord[]>([]);
  const [archived, setArchived] = useState(false);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [confirmingClear, setConfirmingClear] = useState(false);
  const [copyLoad, setCopyLoad] = useState<CopyLoad | null>(null);
  const generation = useRef(0);
  const loadingRef = useRef(false);
  const currentIdRef = useRef(currentId);
  const selectionRef = useRef({ autoSelect, onSelect, onDelete });
  useLayoutEffect(() => {
    currentIdRef.current = currentId;
    selectionRef.current = { autoSelect, onSelect, onDelete };
  }, [currentId, autoSelect, onSelect, onDelete]);
  const refresh = useCallback(() => {
    const ticket = ++generation.current;
    loadingRef.current = true;
    return listTranscripts(archived)
      .then((page) => {
        if (ticket !== generation.current) return;
        setRecords(page.transcripts);
        setCursor(page.next_cursor);
        if (
          selectionRef.current.autoSelect &&
          !currentIdRef.current &&
          page.transcripts[0]
        ) {
          selectionRef.current.onSelect(page.transcripts[0]);
        }
      })
      .catch((error: unknown) => {
        if (ticket !== generation.current) return;
        // Rows and cursor belong to the view just left; keeping them mislabels and mispages.
        setRecords([]);
        setCursor(null);
        toast.error(
          error instanceof Error ? error.message : "Could not load transcripts.",
        );
      })
      .finally(() => {
        if (ticket === generation.current) {
          loadingRef.current = false;
          setLoading(false);
        }
      });
  }, [archived]);
  const refreshRef = useRef(refresh);
  useLayoutEffect(() => {
    refreshRef.current = refresh;
  }, [refresh]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: `latest` is the trigger; a newly saved transcript refetches the list.
  useEffect(() => {
    if (active) void refresh();
    return () => {
      generation.current += 1;
    };
  }, [active, latest, refresh]);
  const loadMore = async () => {
    if (!cursor || loadingRef.current) return;
    const ticket = generation.current;
    loadingRef.current = true;
    setLoading(true);
    try {
      const page = await listTranscripts(archived, cursor);
      if (ticket !== generation.current) return;
      setRecords((current) => [
        ...current,
        ...page.transcripts.filter(
          (record) => !current.some((item) => item.id === record.id),
        ),
      ]);
      setCursor(page.next_cursor);
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : "Could not load more transcripts.",
      );
    } finally {
      if (ticket === generation.current) {
        loadingRef.current = false;
        setLoading(false);
      }
    }
  };
  const mutate = async (
    action: () => Promise<void>,
    removed: string[] | null,
  ) => {
    try {
      await action();
      if (removed === null || removed.includes(currentIdRef.current ?? ""))
        selectionRef.current.onDelete(removed);
      await refreshRef.current();
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : "Could not update transcript history.",
      );
    }
  };
  const recordMenu = (record: TranscriptRecord, triggerClassName: string) => (
      <DropdownMenu onOpenChange={(open) => open && setCopyLoad(preloadCopy(record))}>
        <DropdownMenuTrigger asChild>
          <Button
            variant="ghost"
            size="icon"
            className={triggerClassName}
            title="More"
            aria-label="Transcript actions"
          >
            <HugeiconsIcon icon={MoreVerticalIcon} className="size-3.5" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <ClipSendToMenu handlers={sendHandlersFor(record)} />
          <TranscriptExportItems
            timed={(record.segment_count ?? 0) > 0}
            label={(format) => (
              <>
                <HugeiconsIcon icon={Download01Icon} />
                Download .{format}
              </>
            )}
            onExport={(format) => void downloadRecord(record, format)}
          />
          <DropdownMenuItem
            onClick={() =>
              void copyRecord(
                record,
                copyLoad?.id === record.id ? copyLoad : undefined,
              )
            }
          >
            <HugeiconsIcon icon={Copy01Icon} />
            Copy
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem
            onClick={() =>
              void mutate(
                () => archiveTranscript(record.id, !record.archived),
                [record.id],
              )
            }
          >
            <HugeiconsIcon icon={ArchiveIcon} />
            {record.archived ? "Unarchive" : "Archive"}
          </DropdownMenuItem>
          <DropdownMenuItem
            variant="destructive"
            onClick={() =>
              void mutate(() => deleteTranscript(record.id), [record.id])
            }
          >
            <HugeiconsIcon icon={TrashIcon} />
            Delete
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
  );
  // The open transcript leaves the list, so its row menu moves onto the top row.
  const current =
    records.find((record) => record.id === currentId) ??
    (latest && latest.id === currentId ? latest : null);
  const topRow = top(current ? recordMenu(current, TOP_MENU_TRIGGER) : null);
  return (
    // `contents`: the card is the layout box; this wrapper only holds it and the confirm dialog.
    <div className="contents">
      <ClipsCard
        label="Transcripts"
        title={
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <button
                type="button"
                className="-mx-1.5 inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 transition-colors hover:bg-wash-5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {archived ? "Archived transcripts" : "Transcripts"}
                <HugeiconsIcon
                  icon={ChevronDownStandardIcon}
                  className="size-3.5 text-muted-foreground"
                />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start">
              <DropdownMenuItem onClick={() => setArchived(false)}>
                Transcripts
              </DropdownMenuItem>
              <DropdownMenuItem onClick={() => setArchived(true)}>
                Archived transcripts
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        }
        count={records.length}
        countMore={Boolean(cursor)}
        action={
          !archived && records.length > 0 ? (
            <Button
              type="button"
              variant="ghost"
              onClick={() => setConfirmingClear(true)}
              className={cn(
                CLIPS_HEADER_LINK,
                "h-auto px-0 py-0 font-normal hover:bg-transparent dark:hover:bg-transparent",
              )}
            >
              <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-3.5" />
              Delete all
            </Button>
          ) : null
        }
      >
        {topRow}
        {!topRow && !archived && !loading && records.length === 0 ? (
          <ClipsCardEmpty
            icon={audioWorkflowTab("transcribe").icon}
            title="Transcripts will appear here"
            text={emptyText}
          />
        ) : null}
        {/* The open transcript is the top row, so the list leaves it out. */}
        {records.some((record) => !topRow || record.id !== currentId) ||
        (archived && !loading) ||
        cursor ? (
      <div
        className={cn(CLIPS_LIST, !topRow && "mt-0 border-t-0 pt-0")}
        onScroll={(event) => {
          const el = event.currentTarget;
          if (el.scrollTop + el.clientHeight >= el.scrollHeight - 40)
            void loadMore();
        }}
      >
        {records
          .filter((record) => !topRow || record.id !== currentId)
          .map((record) => (
          <div
            key={record.id}
            className={CLIP_ROW}
          >
            <span aria-hidden="true" className={CLIP_ROW_TILE}>
              <HugeiconsIcon icon={ClosedCaptionIcon} strokeWidth={1.75} className={CLIP_ROW_ICON} />
            </span>
            <button
              type="button"
              className={CLIP_ROW_SELECT}
              onClick={() => {
                if (canSelect()) onSelect(record);
              }}
            >
              <span className="grid min-w-0 flex-1 gap-0.5">
                <span className="truncate text-ui-13" title={record.title}>
                  {record.title}
                </span>
                <span className="truncate text-ui-11p5 text-muted-foreground">
                  {new Date(record.created_at).toLocaleDateString()}
                  {recordBadge(record) ? ` · ${recordBadge(record)}` : ""}
                </span>
              </span>
              {record.duration ? (
                <span className={CLIP_ROW_DURATION}>
                  {formatTimestamp(record.duration)}
                </span>
              ) : null}
            </button>
            <span className={CLIP_ROW_MENU}>{recordMenu(record, ROW_MENU_TRIGGER)}</span>
          </div>
        ))}
        {archived && !loading && !records.length ? (
          <p className="px-3 py-1.5 text-ui-13 text-muted-foreground">
            No archived transcripts.
          </p>
        ) : null}
        {cursor && (
          <Button
            variant="ghost"
            size="sm"
            disabled={loading}
            onClick={() => void loadMore()}
          >
            {loading ? "Loading…" : "Load more"}
          </Button>
        )}
      </div>
        ) : null}
      </ClipsCard>
      <AlertDialog open={active && confirmingClear} onOpenChange={setConfirmingClear}>
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle>Delete all transcripts?</AlertDialogTitle>
            <AlertDialogDescription>
              This permanently deletes all transcripts on this page. Archived transcripts are kept. This
              cannot be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => void mutate(() => deleteTranscript(), null)}
            >
              Delete all
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
