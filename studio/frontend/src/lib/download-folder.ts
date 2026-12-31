// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DOWNLOAD_DIR_STORAGE_KEY = "unsloth.studio.downloadDir";

/** The Model hub's "Download to" folder; null is the Models folder. */
export function getDownloadDir(): string | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    const raw = window.localStorage.getItem(DOWNLOAD_DIR_STORAGE_KEY);
    return raw?.trim() ? raw : null;
  } catch {
    return null;
  }
}

/** A plan is told where downloads go, and answers where these files go and are loaded from. */
export function withDownloadFolder<Body extends object>(body: Body): Body & { download_dir?: string } {
  const download_dir = getDownloadDir();
  return download_dir ? { ...body, download_dir } : body;
}
