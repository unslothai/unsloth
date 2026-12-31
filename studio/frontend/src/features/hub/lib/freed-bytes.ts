// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface SharedFiles {
  /** Positions in the list of rows. */
  companions: number[];
  size_bytes: number;
}

/** What the disk gets back: a file that rows share goes with the last of them. */
export function freedBytes(
  rows: readonly { size_bytes: number }[],
  shared: readonly SharedFiles[] | undefined,
  removed: (position: number) => boolean,
): number {
  const alone = rows.reduce((sum, row, at) => (removed(at) ? sum + row.size_bytes : sum), 0);
  return (shared ?? []).reduce(
    (sum, files) => (files.companions.every(removed) ? sum + files.size_bytes : sum),
    alone,
  );
}
