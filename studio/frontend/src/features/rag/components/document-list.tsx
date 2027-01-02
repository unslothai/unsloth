// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { FileGlyph } from "@/lib/file-icon";
import { Folder02Icon } from "@/lib/folder-icons";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { useMemo, useState } from "react";
import { isLinkedFolderManaged } from "../types/rag";
import { STAGE_LABELS } from "./document-status-chip";
import { groupByLinkedFolder, uploadedFolderName } from "./linked-folder-groups";
import { RagDocumentTrigger } from "./rag-document-trigger";
import { type FolderToRemove, RemoveFolderDialog } from "./remove-folder-dialog";
import {
  UNREAD_PAGES_HELP,
  linkedFolderDocumentsSummary,
  runningPercent,
  unreadPagesNote,
} from "./source-folder-copy";
import { folderCounts } from "./uploaded-folder-chip";
import type { TrackedDocument } from "./use-rag-documents";

const FILTER_FROM = 8;
const PAGE = 200;

type ListRow =
  | { doc: TrackedDocument; path?: string }
  | { folder: string; docs: TrackedDocument[] };

function addedOn(createdAt: string | null | undefined): string | null {
  const date = createdAt ? new Date(createdAt) : null;
  return date && !Number.isNaN(date.getTime())
    ? `Added ${date.toLocaleDateString(undefined, { dateStyle: "medium" })}`
    : null;
}

function DocumentRow({
  doc,
  path = doc.filename,
  onRemove,
  onRetry,
}: {
  doc: TrackedDocument;
  path?: string;
  onRemove?: () => void;
  onRetry?: () => void;
}) {
  const failed = doc.status === "failed";
  const ready = doc.status === "completed";
  const unread = ready && doc.unreadPages?.length ? doc.unreadPages : null;
  const working = !(failed || ready);
  const passages = doc.numChunks ?? 0;
  const about = [
    working ? (doc.stage && STAGE_LABELS[doc.stage]) || "Waiting" : null,
    working && doc.progress != null ? `${runningPercent(doc.progress)}%` : null,
    ready ? `${passages} passage${passages === 1 ? "" : "s"}` : null,
    ready ? addedOn(doc.createdAt) : null,
    isLinkedFolderManaged(doc) ? "From a linked folder" : null,
  ].filter(Boolean);
  const name = (
    <span className="block truncate" title={doc.filename}>
      {path}
    </span>
  );
  return (
    <li
      className={cn(
        "flex items-start gap-2.5 px-3 py-2",
        path !== doc.filename && "pl-9",
      )}
    >
      <FileGlyph
        className={cn(
          "mt-0.5 size-4 shrink-0 text-muted-foreground",
          failed && "text-destructive",
        )}
      />
      <div className="min-w-0 flex-1 text-sm">
        {ready && !doc.id.startsWith("pending_") ? (
          <RagDocumentTrigger documentId={doc.id} filename={doc.filename}>
            <button
              type="button"
              aria-label={`Preview ${doc.filename}`}
              className="block max-w-full rounded-sm text-left font-medium underline-offset-2 hover:underline focus-visible:underline focus-visible:outline-none"
            >
              {name}
            </button>
          </RagDocumentTrigger>
        ) : (
          <span className="block font-medium">{name}</span>
        )}
        {failed ? (
          <span
            className="line-clamp-3 text-xs text-destructive"
            title={doc.error ?? undefined}
          >
            {doc.error || "This file could not be indexed."}
          </span>
        ) : (
          <span className="block truncate text-xs text-muted-foreground">
            {about.join(" · ")}
          </span>
        )}
        {unread ? (
          <span
            className="block text-xs text-amber-700 dark:text-amber-400"
            title={UNREAD_PAGES_HELP}
          >
            {unreadPagesNote(unread)}
          </span>
        ) : null}
      </div>
      <div className="flex shrink-0 items-center gap-1">
        {working ? (
          <Spinner className="m-1.5 size-3.5 text-muted-foreground" />
        ) : null}
        {onRetry && !working ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={onRetry}
            title={unread ? UNREAD_PAGES_HELP : undefined}
            aria-label={`${failed ? "Retry" : "Read again"} ${doc.filename}`}
          >
            {failed ? "Retry" : "Read again"}
          </Button>
        ) : null}
        {onRemove && !working ? (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            onClick={onRemove}
            aria-label={`Remove ${doc.filename}`}
          >
            <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
          </Button>
        ) : null}
      </div>
    </li>
  );
}

function FolderRow({
  name,
  docs,
  open,
  onToggle,
  onRemove,
}: {
  name: string;
  docs: TrackedDocument[];
  open: boolean;
  onToggle: () => void;
  onRemove: () => void;
}) {
  const { indexing, failed } = folderCounts(docs);
  const summary = linkedFolderDocumentsSummary(name, docs.length, indexing, true);
  return (
    <li className="flex items-start gap-2.5 px-3 py-2" data-testid="uploaded-folder">
      <HugeiconsIcon
        icon={Folder02Icon}
        strokeWidth={1.75}
        className="mt-0.5 size-4 shrink-0 text-muted-foreground"
      />
      <button
        type="button"
        aria-expanded={open}
        title={summary.title}
        onClick={onToggle}
        className="min-w-0 flex-1 rounded-sm text-left text-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        <span className="flex items-center gap-1.5 font-medium">
          <span className="truncate">{name}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            className={cn("size-3.5 shrink-0 transition-transform", open && "rotate-180")}
          />
        </span>
        <span className="block text-xs text-muted-foreground">
          {summary.label}
          {failed > 0 ? <span className="text-destructive"> · {failed} failed</span> : null}
        </span>
      </button>
      {indexing > 0 ? (
        <Spinner className="m-1.5 size-3.5 text-muted-foreground" />
      ) : (
        <Button
          type="button"
          variant="ghost"
          size="icon"
          onClick={onRemove}
          aria-label={`Remove folder ${name}`}
        >
          <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
        </Button>
      )}
    </li>
  );
}

export function DocumentList({
  documents,
  dragging,
  canRetry,
  onRetry,
  onRemove,
  onRemoveFolder,
}: {
  documents: TrackedDocument[];
  dragging: boolean;
  canRetry: (id: string) => boolean;
  onRetry: (id: string) => void;
  onRemove: (id: string) => void;
  onRemoveFolder: (ids: string[]) => void;
}) {
  const [filter, setFilter] = useState("");
  const [openFolders, setOpenFolders] = useState<ReadonlySet<string>>(new Set());
  const [removingFolder, setRemovingFolder] = useState<FolderToRemove | null>(null);
  const toggleFolder = (name: string) =>
    setOpenFolders((open) => {
      const next = new Set(open);
      if (!next.delete(name)) next.add(name);
      return next;
    });
  const [limit, setLimit] = useState(PAGE);
  const failed = documents.filter((doc) => doc.status === "failed").length;
  const shown = useMemo((): ListRow[] => {
    const wanted = filter.trim().toLowerCase();
    const rows = wanted
      ? documents.filter((doc) => doc.filename.toLowerCase().includes(wanted))
      : documents;
    const failedFirst = (docs: TrackedDocument[]): ListRow[] =>
      [
        ...docs.filter((doc) => doc.status === "failed"),
        ...docs.filter((doc) => doc.status !== "failed"),
      ].map((doc) => ({ doc }));
    if (wanted) return failedFirst(rows);
    const { folders } = groupByLinkedFolder(rows);
    const grouped = new Set<TrackedDocument>();
    const uploaded: ListRow[] = [];
    for (const [id, docs] of folders) {
      const name = uploadedFolderName(id);
      if (name === null) continue;
      for (const doc of docs) grouped.add(doc);
      uploaded.push({ folder: name, docs });
      if (!openFolders.has(name)) continue;
      const byPath = [...docs].sort((a, b) => a.filename.localeCompare(b.filename));
      for (const doc of byPath) {
        uploaded.push({ doc, path: doc.filename.slice(name.length + 1) });
      }
    }
    return [...uploaded, ...failedFirst(rows.filter((doc) => !grouped.has(doc)))];
  }, [documents, filter, openFolders]);

  return (
    <div className="flex min-w-0 flex-col gap-2">
      <div className="flex min-h-8 items-center justify-between gap-3">
        <span className="shrink-0 text-xs text-muted-foreground">
          {documents.length} file{documents.length === 1 ? "" : "s"}
          {failed ? (
            <span className="text-destructive"> · {failed} failed</span>
          ) : null}
        </span>
        {documents.length >= FILTER_FROM ? (
          <Input
            type="search"
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
            placeholder="Filter files"
            aria-label="Filter files"
            className="h-8 max-w-56"
          />
        ) : null}
      </div>
      {shown.length ? (
        <ul
          className={cn(
            "flex max-h-[45dvh] flex-col divide-y overflow-y-auto scroll-rounded rounded-xl border transition-colors",
            dragging &&
              "bg-wash-3 ring-1 ring-wash-30 dark:bg-wash-5 dark:ring-wash-60",
          )}
        >
          {shown.slice(0, limit).map((row) => {
            if ("folder" in row) {
              return (
                <FolderRow
                  key={`folder:${row.folder}`}
                  name={row.folder}
                  docs={row.docs}
                  open={openFolders.has(row.folder)}
                  onToggle={() => toggleFolder(row.folder)}
                  onRemove={() =>
                    setRemovingFolder({
                      name: row.folder,
                      ids: row.docs.map((doc) => doc.id),
                    })
                  }
                />
              );
            }
            const { doc, path } = row;
            return (
              <DocumentRow
                key={doc.id}
                doc={doc}
                path={path}
                onRemove={
                  isLinkedFolderManaged(doc) ? undefined : () => onRemove(doc.id)
                }
                onRetry={canRetry(doc.id) ? () => onRetry(doc.id) : undefined}
              />
            );
          })}
          {shown.length > limit ? (
            <li className="px-3 py-1.5 text-center">
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => setLimit((n) => n + PAGE)}
              >
                Show {Math.min(PAGE, shown.length - limit)} more
              </Button>
            </li>
          ) : null}
        </ul>
      ) : (
        <p className="rounded-xl border border-dashed py-6 text-center text-sm text-muted-foreground">
          No file name matches that.
        </p>
      )}
      <RemoveFolderDialog
        folder={removingFolder}
        onClose={() => setRemovingFolder(null)}
        onConfirm={onRemoveFolder}
      />
    </div>
  );
}
