// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Spinner } from "@/components/ui/spinner";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { Folder02Icon } from "@/lib/folder-icons";
import { cn } from "@/lib/utils";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useState } from "react";
import { linkedFolderDocumentsSummary } from "./source-folder-copy";
import type { TrackedDocument } from "./use-rag-documents";

export function folderCounts(docs: readonly TrackedDocument[]): {
  indexing: number;
  failed: number;
} {
  return {
    indexing: docs.filter(
      (doc) => doc.status === "pending" || doc.status === "running",
    ).length,
    failed: docs.filter((doc) => doc.status === "failed").length,
  };
}

export function UploadedFolderChip({
  name,
  docs,
  onRemove,
  renderFile,
}: {
  name: string;
  docs: TrackedDocument[];
  onRemove: () => void;
  renderFile: (doc: TrackedDocument, path: string) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const { indexing, failed } = folderCounts(docs);
  const summary = linkedFolderDocumentsSummary(name, docs.length, indexing, true);
  return (
    <div
      className={cn("flex min-w-0 flex-col gap-1.5", open && "basis-full")}
      data-testid="uploaded-folder"
    >
      <div className="inline-flex max-w-full items-center gap-1.5 self-start rounded-full border px-2 py-0.5 text-xs">
        <button
          type="button"
          aria-expanded={open}
          title={summary.title}
          onClick={() => setOpen((value) => !value)}
          className="flex min-w-0 items-center gap-1.5 rounded-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        >
          <HugeiconsIcon icon={Folder02Icon} strokeWidth={2} className="size-3 shrink-0" />
          <span className="truncate font-medium">{name}</span>
          <span className="shrink-0 text-muted-foreground tabular-nums">
            {summary.label}
            {failed > 0 ? (
              <span className="text-destructive"> · {failed} failed</span>
            ) : null}
          </span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            className={cn("size-3 shrink-0 transition-transform", open && "rotate-180")}
          />
        </button>
        {indexing > 0 ? (
          <Spinner className="size-3.5 shrink-0" />
        ) : (
          <button
            type="button"
            onClick={onRemove}
            aria-label={`Remove folder ${name}`}
            className="shrink-0 rounded-full text-muted-foreground hover:text-foreground"
          >
            <HugeiconsIcon icon={Cancel01Icon} className="size-3" />
          </button>
        )}
      </div>
      {open ? (
        <div className="ml-3 flex max-h-72 flex-wrap items-center gap-1.5 overflow-y-auto border-l pl-3">
          {[...docs]
            .sort((a, b) => a.filename.localeCompare(b.filename))
            .map((doc) => renderFile(doc, doc.filename.slice(name.length + 1)))}
        </div>
      ) : null}
    </div>
  );
}
