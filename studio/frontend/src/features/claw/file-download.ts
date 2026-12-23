// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { filesOpenInPanel, openFileInBrowser } from "@/features/browser";
import { translate } from "@/i18n";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";

/** The agent rewrites its files in place, so a cached copy may be an old one. */
async function fetchClawFile(url: string): Promise<Blob | null> {
  const response = await authFetch(url, { cache: "no-store" });
  return response.ok ? response.blob() : null;
}

export async function downloadClawFile(url: string, name: string): Promise<boolean> {
  const blob = await fetchClawFile(url);
  if (!blob) return false;
  try {
    await downloadFile(blob, name);
  } catch (error) {
    if (!isDownloadCancelled(error)) throw error;
  }
  return true;
}

/** Shows a file in the side panel, or saves it where there is none. True once the panel shows it. */
export async function openClawFile(url: string, name: string, mime?: string): Promise<boolean> {
  try {
    if (!filesOpenInPanel()) {
      if (!(await downloadClawFile(url, name))) throw new Error("missing");
      return false;
    }
    const blob = await fetchClawFile(url);
    if (!blob) throw new Error("missing");
    const type = blob.type && blob.type !== "application/octet-stream" ? blob.type : mime;
    openFileInBrowser({ blob, name, contentType: type, key: `claw:${url}` });
    return true;
  } catch {
    toast.error(translate("linkMenu.openFailed", { name }));
    return false;
  }
}

export function sizeLabel(bytes: number | undefined): string {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
