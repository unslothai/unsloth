// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DocumentStatusChip } from "./document-status-chip";
import { RagDocumentTrigger } from "./rag-document-trigger";
import type { TrackedDocument } from "./use-rag-documents";

export function ProjectSourceChip({
  doc,
  label = doc.filename,
  onRemove,
  onRetry,
}: {
  doc: TrackedDocument;
  label?: string;
  onRemove?: () => void;
  onRetry?: () => void;
}) {
  const ready = doc.status === "completed" && !doc.id.startsWith("pending_");
  return (
    <DocumentStatusChip
      filename={label}
      status={doc.status}
      progress={doc.progress}
      stage={doc.stage}
      error={doc.error}
      unreadPages={doc.unreadPages}
      onRemove={onRemove}
      onRetry={onRetry}
      openTrigger={
        ready
          ? (trigger) => (
              <RagDocumentTrigger documentId={doc.id} filename={doc.filename}>
                {trigger}
              </RagDocumentTrigger>
            )
          : undefined
      }
    />
  );
}
