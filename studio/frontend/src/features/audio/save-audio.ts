// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import {
  downloadBlobStreaming,
  downloadFile,
  downloadUrl,
  isDownloadCancelled,
} from "@/lib/native-files";
import { toast } from "@/lib/toast";

/** CSP blocks fetch() of blob: URLs on desktop. */
export async function saveAudio(
  filename: string,
  url: string | null,
  load: (() => Promise<Blob>) | null,
): Promise<void> {
  try {
    if (load && (!url || (isTauri && url.startsWith("blob:")))) {
      const blob = await load();
      await (isTauri
        ? downloadBlobStreaming(blob, filename)
        : downloadFile(blob, filename, blob.type || "audio/wav"));
    } else if (url) {
      await downloadUrl(url, filename);
    }
  } catch (error) {
    if (isDownloadCancelled(error)) return;
    toast.error("Could not save audio", {
      description: error instanceof Error ? error.message : undefined,
    });
  }
}
