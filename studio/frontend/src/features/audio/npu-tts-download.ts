// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { followNpuDownload, refreshNpuStatus } from "@/features/npu";
import { type NpuTtsModel, npuTtsDownloaded } from "./npu-speech";

/** False when the download failed or was cancelled; the download itself says so. */
export async function downloadNpuTts(
  model: NpuTtsModel,
  onDownload?: () => void,
): Promise<boolean> {
  const here = async () =>
    npuTtsDownloaded((await refreshNpuStatus()).tts_models, model.id);
  if (await here()) return true;
  onDownload?.();
  return (await followNpuDownload(model.downloadId)) && (await here());
}
