// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DATASET_CACHE_RECHECK_LIMIT = 3;

let currentKey: string | null = null;
let attempts = 0;

/** cachePath would re-arm the recheck loop. */
export interface DatasetRecheckSelection {
  dataset: string;
  subset: string | null;
  split: string;
  streaming: boolean;
}

export function datasetCacheRecheckKey(selection: DatasetRecheckSelection): string {
  return JSON.stringify([
    selection.dataset,
    selection.subset,
    selection.split,
    selection.streaming,
  ]);
}

export function claimDatasetCacheRecheck(key: string): boolean {
  if (currentKey !== key) {
    currentKey = key;
    attempts = 0;
  }
  if (attempts >= DATASET_CACHE_RECHECK_LIMIT) {
    return false;
  }
  attempts += 1;
  return true;
}

export function resetDatasetCacheRecheckBudget(): void {
  currentKey = null;
  attempts = 0;
}
