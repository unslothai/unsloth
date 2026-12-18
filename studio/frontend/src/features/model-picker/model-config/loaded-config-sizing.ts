// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PerModelConfig } from "./per-model-config";

/** The loaded model's editor config, with the saved context and parallel slots kept where the live
  load has none: a load this tab did not make (an API client's) leaves them blank, and a Load or
  Save from that draft would wipe them from the saved row. */
export function withSavedSizing(
  loaded: PerModelConfig,
  saved: PerModelConfig | null,
): PerModelConfig {
  if (!saved) {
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
