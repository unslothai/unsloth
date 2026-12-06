// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Only growth between readings is a re-download (#9094); partial totals are normal. */

export interface CacheMissWatch {
  readonly bytes: number | null;
}

export interface CacheMissReading {
  readonly downloaded_bytes?: number | null;
  readonly expected_bytes?: number | null;
  readonly progress?: number | null;
  readonly cache_measured?: boolean | null;
}

export const EMPTY_CACHE_MISS_WATCH: CacheMissWatch = { bytes: null };

export const CACHE_MISS_DOWNLOAD_DESCRIPTION =
  "The cached copy is incomplete, so the missing files are downloading from Hugging Face.";

export interface CacheMissVerdict {
  readonly started: boolean;
  readonly watch: CacheMissWatch;
  readonly percent: number | null;
}

export function watchCacheMissDownload(
  watch: CacheMissWatch,
  reading: CacheMissReading | null | undefined,
): CacheMissVerdict {
  if (!reading || reading.cache_measured === false) {
    return { started: false, watch, percent: null };
  }
  const progress = reading.progress ?? 0;
  if (progress >= 1) {
    return { started: false, watch: EMPTY_CACHE_MISS_WATCH, percent: null };
  }
  const bytes = reading.downloaded_bytes ?? 0;
  if (!Number.isFinite(bytes) || bytes < 0) {
    return { started: false, watch, percent: null };
  }
  const previous = watch.bytes;
  if (previous != null && bytes > previous) {
    const expected = reading.expected_bytes ?? 0;
    return {
      started: true,
      watch: { bytes },
      percent: expected > 0 ? Math.round(progress * 100) : null,
    };
  }
  return { started: false, watch: { bytes }, percent: null };
}

/**
 * Which reading follows a load's download: a GGUF quant read by variant whenever the caller knows its
 * size or the load fetches a standalone Engram table. The repo-wide reading cannot see a table under
 * engram/ (it measures the repo's default snapshot), so an Engram switch read that way never moved.
 */
export function loadProgressReadsVariant(load: {
  ggufVariant?: string | null;
  expectedBytes?: number | null;
  engramPrecision?: string | null;
}): boolean {
  return Boolean(load.ggufVariant && ((load.expectedBytes ?? 0) > 0 || load.engramPrecision));
}
