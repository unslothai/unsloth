// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CachedModelRepo } from "../../chat/api/chat-api.ts";
import { epochMillisecondsToSeconds } from "../../hub/inventory/inventory-timestamps.ts";
import type { LocalInventoryRow } from "../../hub/inventory/types.ts";

/** LTX-2.3 and LTX-2.5 are one file without a config, so only the local list knows that they are whole. */
export function oneFileModelRepos(
  localRows: readonly LocalInventoryRow[],
): CachedModelRepo[] {
  return localRows
    .filter(
      (row) =>
        row.source === "hf_cache" && row.oneFileReady && row.activeCache !== false && row.repoId,
    )
    .map((row) => ({
      repo_id: row.repoId ?? "",
      load_id: row.loadId,
      cache_path: row.path,
      size_bytes: row.bytes ?? 0,
      total_size_bytes: row.totalBytes,
      last_modified: epochMillisecondsToSeconds(row.updatedAt),
      partial: false,
      task: row.task ?? null,
      single_file: true,
    }));
}
