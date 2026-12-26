// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { apiUrl } from "@/lib/api-base";
import { downloadFile, downloadShortLivedUrl, isDownloadCancelled } from "@/lib/native-files";

import { type SandboxFile, sandboxFilePath, sandboxRoutePrefix } from "./sandbox-files";

function isDesktopSandboxDownloadFailure(error: unknown): boolean {
  return (
    error instanceof TypeError ||
    (error instanceof Error && /status\s+\d+|failed to fetch|network/i.test(error.message))
  );
}

// Stream directly to disk: artifacts can be gigabytes.
export async function saveSandboxFile(
  sessionId: string,
  name: string,
  saveAs = name,
): Promise<void> {
  const path = sandboxFilePath(sessionId, name);
  try {
    await downloadShortLivedUrl(saveAs, async () => {
      const query = new URLSearchParams({ session_id: sessionId, filename: name });
      const response = await authFetch(apiUrl(`/api/inference/sandbox-download-link?${query}`), {
        method: "POST",
      });
      if (!response.ok) throw new Error(`Download refused (${response.status})`);
      const { token } = (await response.json()) as { token: string };
      const separator = path.includes("?") ? "&" : "?";
      return apiUrl(`${path}${separator}download_token=${encodeURIComponent(token)}`);
    });
    return;
  } catch (error) {
    if (isDownloadCancelled(error) || !isDesktopSandboxDownloadFailure(error)) {
      throw error;
    }
  }

  const response = await authFetch(apiUrl(path));
  if (!response.ok) throw new Error(`Download failed (${response.status})`);
  const blob = await response.blob();
  await downloadFile(blob, saveAs, blob.type || undefined);
}

export async function listSandboxFiles(sessionId: string): Promise<SandboxFile[]> {
  const { prefix, query } = sandboxRoutePrefix(sessionId);
  const response = await authFetch(apiUrl(`${prefix}${query}`));
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const { files } = (await response.json()) as { files?: unknown };
  if (!Array.isArray(files)) return [];
  return files.flatMap((entry: { name?: unknown; size?: unknown; modified?: unknown } | null) => {
    if (!entry || typeof entry.name !== "string" || !entry.name) {
      return [];
    }
    const size = typeof entry.size === "number" && entry.size >= 0 && Number.isSafeInteger(entry.size)
      ? entry.size : null;
    const modified = typeof entry.modified === "number" ? { modified: entry.modified } : {};
    return [{ name: entry.name, size, ...modified }];
  });
}

