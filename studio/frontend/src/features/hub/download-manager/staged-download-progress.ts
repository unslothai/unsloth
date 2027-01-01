// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function stagedEntryTransferredBytes(
  entryBytes: number,
  progress:
    | { expectedBytes: number; downloadedBytes: number; measuredTransfer?: boolean }
    | null
    | undefined,
  previous = 0,
): number {
  const missing = Math.max(0, entryBytes);
  if (!progress) {
    return 0;
  }
  if (progress.measuredTransfer === false) {
    return Math.min(missing, Math.max(0, previous));
  }
  const cached = Math.max(0, progress.expectedBytes - missing);
  return Math.min(missing, Math.max(0, progress.downloadedBytes - cached));
}
