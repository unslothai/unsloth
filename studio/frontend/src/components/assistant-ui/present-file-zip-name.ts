// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Pure helpers for the present_file handover: the model-named archive (a safe single path segment,
// so a stray separator or control character cannot reshape the save) and the Download all size
// guard (eager loading holds every file in memory, so the set is bounded in bytes as well as count).

// eslint-disable-next-line no-control-regex -- save names may carry any control character.
const INVALID_CHARS = /[<>:"/\\|?*\u0000-\u001f]/g;
const MAX_NAME_CHARS = 120;
const FALLBACK_ZIP_NAME = "presented-files.zip";

export function presentFileZipName(raw: unknown): string {
  if (typeof raw !== "string") return FALLBACK_ZIP_NAME;
  // A path the model echoed back keeps only its last segment; the rest is noise in a save dialog.
  const base = raw.split(/[/\\]/).pop() ?? "";
  const cleaned = base
    .replace(INVALID_CHARS, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/[. ]+$/, "");
  if (!cleaned) return FALLBACK_ZIP_NAME;
  // Stripping .zip can expose a trailing separator the earlier trim missed ("file .zip" -> "file ").
  const stem = cleaned.replace(/\.zip$/i, "").replace(/[. ]+$/, "");
  if (!stem) return FALLBACK_ZIP_NAME;
  return `${stem.slice(0, MAX_NAME_CHARS)}.zip`;
}

// Eager loading holds every file in memory at once; past this, download the files individually.
// Exported because the card also enforces it against the bytes actually fetched: persisted sizes
// can be stale when a file was overwritten after the handover.
export const DOWNLOAD_ALL_MAX_BYTES = 512 * 1024 * 1024;

/** True when the presented set is too large to zip together. A null size (only possible on a stale
 *  wrapper; this backend always stats) counts as zero: the 25-file cap still bounds the count. */
export function exceedsDownloadAllLimit(
  files: readonly { size?: number | null }[],
): boolean {
  return files.reduce((sum, file) => sum + (file.size ?? 0), 0) > DOWNLOAD_ALL_MAX_BYTES;
}
