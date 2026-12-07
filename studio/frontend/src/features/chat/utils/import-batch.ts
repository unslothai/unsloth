// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ImportSource,
  fileImportSource,
  importConversationsFromSource,
} from "./chat-import";
import { chatImportOrder } from "./chat-import-names";

/** One file of a multi-file or folder import; opened only when its turn comes. */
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
  /** Files that held no conversations. */
  empty: number;
  /** Files that could not be read at all, by name. */
  unreadable: string[];
  /** Files that stopped partway after saving some chats, by name. */
  partial: string[];
}

/** Picked files or a picked folder (webkitRelativePath), filtered to chat exports, in path order. */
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

/** Imports one file after another, so a bad file is reported and the rest still come in. */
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
  };
  for (const [index, item] of items.entries()) {
    onProgress?.({
      file: index + 1,
      files: items.length,
      imported: result.imported,
    });
    // A file that throws partway keeps what it saved: its last progress is the count.
    let latest = { imported: 0, failed: 0 };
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
      if (latest.imported === 0 && latest.failed === 0) result.empty += 1;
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
