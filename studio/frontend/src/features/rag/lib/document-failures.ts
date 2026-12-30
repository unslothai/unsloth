// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Row = { id: string; filename: string; status: string };

export function createDocumentFailures() {
  const failures = new Map<string, "baseline" | "reported">();
  const jobs = new Map<string, string>();
  let hasList = false;

  const failed = (id: string) => {
    if (failures.has(id)) return false;
    failures.set(id, "reported");
    return true;
  };

  return {
    started(id: string, jobId: string) {
      const previous = jobs.get(id);
      if (failures.get(id) === "baseline" || (previous !== undefined && previous !== jobId)) {
        failures.delete(id);
      }
      jobs.set(id, jobId);
    },
    failed,
    listed: (rows: readonly Row[]) => {
      let found: Row | undefined;
      for (const row of rows) {
        if (row.status === "failed") {
          if (!hasList && !jobs.has(row.id)) failures.set(row.id, "baseline");
          else if (failed(row.id)) found ??= row;
        } else {
          failures.delete(row.id);
          if (row.status === "completed") jobs.delete(row.id);
        }
      }
      hasList = true;
      return found;
    },
  };
}
