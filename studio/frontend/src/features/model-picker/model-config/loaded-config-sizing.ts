// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PerModelConfig } from "./per-model-config";

const sizing = (c: PerModelConfig) =>
  [c.customContextLength ?? null, c.maxSeqLength ?? null, c.nParallel ?? null].join();

/** A load this tab did not make (an API client's) has no context or slots; a Load or Save from that
  draft would wipe them from the saved row. A one-time load's own Auto sizing is kept as sent. */
export function withSavedSizing(
  loaded: PerModelConfig,
  saved: PerModelConfig | null,
  loadedOnce: PerModelConfig | null = null,
): PerModelConfig {
  if (!saved || (loadedOnce && sizing(loadedOnce) === sizing(loaded))) {
    return loaded;
  }
  const noLivePin =
    loaded.customContextLength == null && loaded.maxSeqLength == null;
  return {
    ...loaded,
    ...(noLivePin && {
      customContextLength: saved.customContextLength,
      maxSeqLength: saved.maxSeqLength,
    }),
    nParallel: loaded.nParallel ?? saved.nParallel,
  };
}
