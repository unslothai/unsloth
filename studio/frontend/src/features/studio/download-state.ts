// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type DownloadProgressReading = {
  downloaded_bytes: number;
  completed_bytes: number;
  expected_bytes: number;
  progress: number;
  complete_on_disk?: boolean;
  cache_path?: string | null;
};

export type DownloadState = {
  downloadedBytes: number;
  completedBytes: number;
  totalBytes: number;
  percent: number;
  cachePath: string | null;
  completeOnDisk: boolean;
  settled: boolean;
  // An orphaned `.incomplete` blob never settles, yet isn't moving.
  moving: boolean;
};

export const EMPTY_DOWNLOAD_STATE: DownloadState = {
  downloadedBytes: 0,
  completedBytes: 0,
  totalBytes: 0,
  percent: 0,
  cachePath: null,
  completeOnDisk: false,
  settled: false,
  moving: false,
};

// Runs fetch subsets; a standstill is settled.
export function downloadStateFromProgress(
  reading: DownloadProgressReading,
  previous: DownloadState = EMPTY_DOWNLOAD_STATE,
): DownloadState {
  const completeOnDisk = reading.complete_on_disk ?? false;
  const totalBytes = reading.expected_bytes;
  const downloadedBytes = reading.downloaded_bytes;
  const completedBytes = reading.completed_bytes;
  const nothingInFlight = downloadedBytes > 0 && downloadedBytes === completedBytes;
  const unchanged =
    downloadedBytes === previous.downloadedBytes &&
    completedBytes === previous.completedBytes;
  return {
    downloadedBytes,
    completedBytes,
    totalBytes,
    percent: totalBytes > 0 ? Math.min(100, Math.round(reading.progress * 100)) : 0,
    cachePath: reading.cache_path ?? null,
    completeOnDisk,
    settled: completeOnDisk || (nothingInFlight && unchanged),
    moving: !completeOnDisk && !unchanged,
  };
}

export function coerceCachedStateReady(state: DownloadState): DownloadState {
  if (!state.cachePath) return state;
  if (!state.settled && state.downloadedBytes > 0 && state.percent < 100) {
    return state;
  }
  if (state.downloadedBytes <= 0) {
    return state.totalBytes > 0
      ? state
      : { ...state, percent: 100, settled: true };
  }
  return {
    ...state,
    completedBytes: state.downloadedBytes,
    totalBytes: state.downloadedBytes,
    percent: 100,
    settled: true,
  };
}
