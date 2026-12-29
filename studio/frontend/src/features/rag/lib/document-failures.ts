// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Row = { id: string; filename: string; status: string };

/** Finds documents that failed while being watched, not ones that had failed before. */
export function createDocumentFailures() {
  const failed = new Set<string>();
  const indexing = new Set<string>();
  let hasList = false;

  const newlyFailed = (rows: readonly Row[], anyNew: boolean): Row | undefined => {
    let found: Row | undefined;
    for (const row of rows) {
      const wasIndexing = indexing.delete(row.id);
      if (row.status === "failed") {
        if (!failed.has(row.id) && (wasIndexing || anyNew)) found ??= row;
        failed.add(row.id);
        continue;
      }
      failed.delete(row.id);
      if (row.status === "pending" || row.status === "running") indexing.add(row.id);
    }
    return found;
  };

  return {
    shown: (rows: readonly Row[]) => newlyFailed(rows, false),
    listed: (rows: readonly Row[]) => {
      const anyNew = hasList;
      hasList = true;
      return newlyFailed(rows, anyNew);
    },
  };
}
