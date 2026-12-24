// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { FileGlyph } from "@/lib/file-icon";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { useMemo, useState } from "react";
import { isLinkedFolderManaged } from "../types/rag";
import { STAGE_LABELS } from "./document-status-chip";
import { RagDocumentTrigger } from "./rag-document-trigger";
import {
  UNREAD_PAGES_HELP,
  runningPercent,
  unreadPagesNote,
} from "./source-folder-copy";
import type { TrackedDocument } from "./use-rag-documents";

const FILTER_FROM = 8;
const PAGE = 200;

function addedOn(createdAt: string | null | undefined): string | null {
  const date = createdAt ? new Date(createdAt) : null;
  return date && !Number.isNaN(date.getTime())
    ? `Added ${date.toLocaleDateString(undefined, { dateStyle: "medium" })}`
    : null;
}

function DocumentRow({
  doc,
  onRemove,
  onRetry,
}: {
  doc: TrackedDocument;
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
      {doc.filename}
    </span>
  );
  return (
    <li className="flex items-start gap-2.5 px-3 py-2">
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

/** A knowledge base's files: failed ones first, each with why it failed and a way to try again. */
export function DocumentList({
  documents,
  dragging,
  canRetry,
  onRetry,
  onRemove,
}: {
  documents: TrackedDocument[];
  dragging: boolean;
  canRetry: (id: string) => boolean;
  onRetry: (id: string) => void;
  onRemove: (id: string) => void;
}) {
  const [filter, setFilter] = useState("");
  const [limit, setLimit] = useState(PAGE);
  const failed = documents.filter((doc) => doc.status === "failed").length;
  const shown = useMemo(() => {
    const wanted = filter.trim().toLowerCase();
    const rows = wanted
      ? documents.filter((doc) => doc.filename.toLowerCase().includes(wanted))
      : documents;
    return [
      ...rows.filter((doc) => doc.status === "failed"),
      ...rows.filter((doc) => doc.status !== "failed"),
    ];
  }, [documents, filter]);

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
          {shown.slice(0, limit).map((doc) => (
            <DocumentRow
              key={doc.id}
              doc={doc}
              onRemove={
                isLinkedFolderManaged(doc) ? undefined : () => onRemove(doc.id)
              }
              onRetry={canRetry(doc.id) ? () => onRetry(doc.id) : undefined}
            />
          ))}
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
    </div>
  );
}
