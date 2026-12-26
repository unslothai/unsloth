// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ImportResult,
  type ImportSource,
  fileImportSource,
  importConversationsFromSource,
} from "./chat-import";
import { chatImportOrder } from "./chat-import-names";

export interface ImportBatchItem {
  name: string;
  open: () => Promise<ImportSource>;
}

export interface ImportBatchProgress {
  file: number;
  files: number;
  imported: number;
}

export interface ImportBatchResult {
  imported: number;
  failed: number;
  files: number;
  empty: number;
  unreadable: string[];
  partial: string[];
  updated: number;
  unchanged: number;
}

export function fileBatch(files: Iterable<File>): ImportBatchItem[] {
  return chatImportOrder(
    [...files].map((file) => ({
      file,
      path: file.webkitRelativePath || file.name,
    })),
  ).map(({ file, path }) => ({
    name: path,
    open: async () => fileImportSource(file),
  }));
}

export async function importChatBatch(
  items: ImportBatchItem[],
  projectId: string | null | undefined,
  onProgress?: (progress: ImportBatchProgress) => void,
): Promise<ImportBatchResult> {
  const result: ImportBatchResult = {
    imported: 0,
    failed: 0,
    files: items.length,
    empty: 0,
    unreadable: [],
    partial: [],
    updated: 0,
    unchanged: 0,
  };
  for (const [index, item] of items.entries()) {
    onProgress?.({
      file: index + 1,
      files: items.length,
      imported: result.imported,
    });
    // A file that throws partway keeps what it saved: its last progress is the count.
    let latest: ImportResult = { imported: 0, failed: 0 };
    try {
      const before = result.imported;
      latest = await importConversationsFromSource(
        await item.open(),
        projectId,
        {
          onProgress: ({ imported, failed }) => {
            latest = { imported, failed };
            onProgress?.({
              file: index + 1,
              files: items.length,
              imported: before + imported,
            });
          },
        },
      );
      const known = (latest.updated ?? 0) + (latest.unchanged ?? 0);
      if (latest.imported + latest.failed + known === 0) result.empty += 1;
      result.updated += latest.updated ?? 0;
      result.unchanged += latest.unchanged ?? 0;
    } catch {
      (latest.imported > 0 ? result.partial : result.unreadable).push(
        item.name,
      );
    }
    result.imported += latest.imported;
    result.failed += latest.failed;
  }
  return result;
}
