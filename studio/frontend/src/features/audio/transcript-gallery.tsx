// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
  MoreHorizontalIcon,
} from "@hugeicons/core-free-icons";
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
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { LoadFailed, SmallButton } from "./simple/look";
import { SimpleTranscripts } from "./simple/transcript-list";
import { downloadTranscript } from "./transcript-download";
import { copyToClipboard, copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { offerUndoDelete } from "@/lib/undoable-delete";
import {
  archiveTranscript,
  deleteTranscript,
  deleteTranscripts,
  listTranscripts,
} from "./api";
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
import { useCreateView } from "@/features/create/create-store";
import { useSimpleFilter } from "./simple/filter";
import type { TranscriptSource } from "./transcript-model";
import type { TranscriptRecord } from "./transcript-stream";

const FORMAT_LABELS: Record<TranscriptExportFormat, [name: string, kind: string]> = {
  srt: ["Subtitles", ".srt"],
  docx: ["Word", ".docx"],
  pdf: ["PDF", ".pdf"],
  txt: ["Plain text", ".txt"],
  vtt: ["Web subtitles", ".vtt"],
  json: ["Data", ".json"],
};

export function TranscriptExportItems({
  timed,
  onExport,
}: {
  timed: boolean;
  onExport: (format: TranscriptExportFormat) => void;
}) {
  return TRANSCRIPT_EXPORT_FORMATS.map((format) => {
    const blocked = !timed && (format === "srt" || format === "vtt");
    const [name, kind] = FORMAT_LABELS[format];
    return (
      <DropdownMenuItem
        key={format}
        disabled={blocked}
        onClick={() => onExport(format)}
      >
        {name}
        <span className="ml-auto pl-3 text-ui-11p5 text-muted-foreground">
          {blocked ? "Needs times" : kind}
        </span>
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
  if (!needsSavedTimings("txt", record)) return null;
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

export type TranscriptSendHandlers = (transcript: {
  text: string;
  source?: TranscriptSource | null;
  duration: number | null;
}) => ClipSendHandlers;

export function TranscriptGallery({
  active,
  currentId,
  latest,
  onSelect,
  onFocusCurrent,
  onDelete,
  canSelect,
  sendHandlersFor,
  top,
  listed = true,
}: {
  top: (currentMenu: ReactNode) => ReactNode;
  listed?: boolean;
  active: boolean;
  currentId: string | null;
  latest: TranscriptRecord | null;
  onSelect: (record: TranscriptRecord) => void;
  onFocusCurrent?: () => void;
  onDelete: (ids: string[] | null) => void;
  canSelect: () => boolean;
  sendHandlersFor: TranscriptSendHandlers;
}) {
  const [records, setRecords] = useState<TranscriptRecord[]>([]);
  const archived = useSimpleFilter((state) => state.archived);
  const sort = useCreateView((state) => state.sorts.audio);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [clearing, setClearing] = useState<readonly string[] | null>(null);
  const [copyLoad, setCopyLoad] = useState<CopyLoad | null>(null);
  const [archivedIds, setArchivedIds] = useState<readonly string[]>([]);
  const [menuOf, setMenuOf] = useState<string | null>(null);
  const [leaving, setLeaving] = useState<readonly string[]>([]);
  const query = useCreateView((state) => state.query);
  const trimmedQuery = query.trim();
  const [search, setSearch] = useState("");
  const [searched, setSearched] = useState("");
  useEffect(() => {
    const timer = setTimeout(() => setSearch(trimmedQuery), trimmedQuery ? 250 : 0);
    return () => clearTimeout(timer);
  }, [trimmedQuery]);
  const generation = useRef(0);
  const loadingRef = useRef(false);
  const currentIdRef = useRef(currentId);
  const selectionRef = useRef({ onDelete });
  useLayoutEffect(() => {
    currentIdRef.current = currentId;
    selectionRef.current = { onDelete };
  }, [currentId, onDelete]);
  const refresh = useCallback(() => {
    const ticket = ++generation.current;
    loadingRef.current = true;
    return listTranscripts(archived, null, search, sort)
      .then((page) => {
        if (ticket !== generation.current) return;
        setRecords(page.transcripts);
        setSearched(search);
        setCursor(page.next_cursor);
        setFailed(false);
        if (page.transcripts.length > 0) setArchivedIds([]);
        else if (!(archived || search))
          void listTranscripts(true).then(
            (kept) => setArchivedIds(kept.transcripts.map(({ id }) => id)),
            () => undefined,
          );
      })
      .catch((error: unknown) => {
        if (ticket !== generation.current) return;
        // Rows and cursor belong to the view just left; keeping them mislabels and mispages.
        setRecords([]);
        setSearched(search);
        setCursor(null);
        setFailed(true);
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
  }, [archived, search, sort]);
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
    if (!cursor || loadingRef.current || trimmedQuery !== searched) return;
    const ticket = generation.current;
    loadingRef.current = true;
    setLoading(true);
    try {
      const page = await listTranscripts(archived, cursor, search, sort);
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
  const askClear = async () => {
    const ids = records.map(({ id }) => id);
    try {
      for (let before = cursor; before; ) {
        const page = await listTranscripts(false, before, "", sort);
        ids.push(...page.transcripts.map(({ id }) => id));
        before = page.next_cursor;
      }
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not load transcripts.",
      );
      return;
    }
    setClearing([...new Set(ids)]);
  };
  const remove = async (record: TranscriptRecord) => {
    const back = async () => {
      if (!record.archived) await archiveTranscript(record.id, false);
      setLeaving((ids) => ids.filter((id) => id !== record.id));
      await refreshRef.current();
    };
    try {
      if (!record.archived) await archiveTranscript(record.id, true);
    } catch (error) {
      toast.error("Could not delete the transcript", {
        description: error instanceof Error ? error.message : undefined,
      });
      return;
    }
    setLeaving((ids) => [...ids, record.id]);
    if (record.id === currentIdRef.current)
      selectionRef.current.onDelete([record.id]);
    await refreshRef.current();
    offerUndoDelete("Transcript deleted", {
      undo: back,
      commit: (closing) => deleteTranscript(record.id, { keepalive: closing }),
    });
  };
  const recordMenu = (record: TranscriptRecord, open: boolean) => (
    <DropdownMenu modal={!open} onOpenChange={(shown) => {
        setMenuOf(shown ? record.id : null);
        if (shown) setCopyLoad(preloadCopy(record));
      }}>
      <DropdownMenuTrigger asChild>
        <SmallButton icon={MoreHorizontalIcon} label="More" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="create-menu">
        <ClipSendToMenu handlers={sendHandlersFor(record)} />
        {open ? null : (
          <DropdownMenuSub>
            <DropdownMenuSubTrigger>
              <HugeiconsIcon icon={Download01Icon} />
              Save as
            </DropdownMenuSubTrigger>
            <DropdownMenuSubContent className="create-menu w-60">
              <TranscriptExportItems
                timed={(record.segment_count ?? 0) > 0}
                onExport={(format) => void downloadRecord(record, format)}
              />
            </DropdownMenuSubContent>
          </DropdownMenuSub>
        )}
        <DropdownMenuItem
          onClick={() =>
            void copyRecord(
              record,
              copyLoad?.id === record.id ? copyLoad : undefined,
            )
          }
        >
          <HugeiconsIcon icon={Copy01Icon} />
          Copy the text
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
          onClick={() => void remove(record)}
        >
          <HugeiconsIcon icon={TrashIcon} />
          Delete
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
  const current =
    records.find((record) => record.id === currentId) ??
    (latest && latest.id === currentId ? latest : null);
  const topRow = top(current ? recordMenu(current, true) : null);
  const others = records.filter(
    ({ id }) => !(leaving.includes(id) || (!searched && topRow && id === currentId)),
  );
  const hasArchived = archivedIds.some((id) => !leaving.includes(id));
  const listShown =
    listed && (others.length > 0 || cursor || archived || hasArchived || trimmedQuery !== "");
  const rows = listed && failed ? (
    <LoadFailed
      busy={loading}
      onRetry={() => {
        setLoading(true);
        void refresh();
      }}
    >
      Could not load your transcripts.
    </LoadFailed>
  ) : listShown && (
    <SimpleTranscripts
      records={others}
      query={query}
      loading={loading || trimmedQuery !== searched}
      archived={archived}
      byDay={sort.by === "updated"}
      onClear={!archived && !trimmedQuery && !searched && records.length > 0 ? () => void askClear() : null}
      onMore={cursor ? () => void loadMore() : null}
      onOpen={(record) => {
        if (topRow && record.id === currentId) {
          onFocusCurrent?.();
          return;
        }
        if (canSelect()) onSelect(record);
      }}
      menuOf={(record) => recordMenu(record, false)}
      held={menuOf}
    />
  );
  return (
    <div className="contents">
      {topRow}
      {rows}
      <AlertDialog open={active && clearing !== null} onOpenChange={(open) => !open && setClearing(null)}>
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
              onClick={() => clearing && void mutate(() => deleteTranscripts(clearing), [...clearing])}
            >
              Delete all
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
