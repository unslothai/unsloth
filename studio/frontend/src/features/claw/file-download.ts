// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";

/** False when the file is gone or too large to serve. */
export async function downloadClawFile(url: string, name: string): Promise<boolean> {
  const response = await authFetch(url);
  if (!response.ok) return false;
  try {
    await downloadFile(await response.blob(), name);
  } catch (error) {
    if (!isDownloadCancelled(error)) throw error;
  }
  return true;
}

export function sizeLabel(bytes: number | undefined): string {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
