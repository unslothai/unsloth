// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { listLinkedFolders } from "../api/rag-api";
import { type RagDocument, isLinkedFolderManaged } from "../types/rag";

export function useLinkedFolderNames(
  projectId: string | null,
  folderIds: string,
): ReadonlyMap<string, string> {
  const [names, setNames] = useState<ReadonlyMap<string, string>>(new Map());
  useEffect(() => {
    if (!projectId || !folderIds) return;
    let cancelled = false;
    listLinkedFolders({ type: "project", id: projectId })
      .then((folders) => {
        if (cancelled) return;
        setNames(new Map(folders.map((f) => [f.id, f.displayName])));
      })
      .catch(() => {
      });
    return () => {
      cancelled = true;
    };
  }, [projectId, folderIds]);
  return names;
}

const UPLOADED = "uploaded:";

function uploadedFolderOf(doc: RagDocument): string | null {
  const end = doc.filename.indexOf("/");
  return end > 0 && !isLinkedFolderManaged(doc)
    ? doc.filename.slice(0, end)
    : null;
}

/** Null for a linked folder's id. */
export function uploadedFolderName(folderId: string): string | null {
  return folderId.startsWith(UPLOADED) ? folderId.slice(UPLOADED.length) : null;
}

/** A chat's cards: a file that needs Retry keeps its own, as a folder card has none. */
export function groupForCards<T extends RagDocument>(docs: T[]) {
  const needsRetry = (doc: T) =>
    !isLinkedFolderManaged(doc) &&
    (doc.status === "failed" || Boolean(doc.unreadPages?.length));
  const { loose, folders } = groupByLinkedFolder(
    docs.filter((doc) => !needsRetry(doc)),
  );
  return { loose: [...docs.filter(needsRetry), ...loose], folders };
}

/** A folder is one item: it can hold thousands of files. */
export function groupByLinkedFolder<T extends RagDocument>(
  docs: T[],
): {
  loose: T[];
  folders: [string, T[]][];
} {
  const loose: T[] = [];
  const folders = new Map<string, T[]>();
  for (const doc of docs) {
    const uploaded = uploadedFolderOf(doc);
    const folderId = doc.linkedFolderId ?? (uploaded && UPLOADED + uploaded);
    if (!folderId) {
      loose.push(doc);
      continue;
    }
    const group = folders.get(folderId);
    if (group) group.push(doc);
    else folders.set(folderId, [doc]);
  }
  return { loose, folders: [...folders] };
}
