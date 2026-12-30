// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Row = { id: string; filename: string; status: string };

export function createDocumentFailures() {
  const reported = new Set<string>();
  const local = new Set<string>();
  let hasList = false;

  const failed = (id: string) => {
    local.delete(id);
    if (reported.has(id)) return false;
    reported.add(id);
    return true;
  };

  return {
    started(id: string) {
      reported.delete(id);
      local.add(id);
    },
    failed,
    listed: (rows: readonly Row[]) => {
      let found: Row | undefined;
      for (const row of rows) {
        if (row.status === "failed") {
          const notify = hasList || local.has(row.id);
          if (failed(row.id) && notify) found ??= row;
        } else {
          reported.delete(row.id);
          if (row.status === "completed") local.delete(row.id);
        }
      }
      hasList = true;
      return found;
    },
  };
}
