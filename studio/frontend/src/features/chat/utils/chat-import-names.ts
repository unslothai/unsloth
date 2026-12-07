// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const CHAT_IMPORT_EXTENSIONS = [
  "json",
  "jsonl",
  "ndjson",
  "csv",
  "md",
  "markdown",
  "zip",
] as const;

export function isChatImportName(path: string): boolean {
  const parts = path.split(/[\\/]/);
  // Hidden files and folders (.git, .DS_Store) are never chat exports.
  if (parts.some((part) => part.startsWith("."))) return false;
  const extension = parts.at(-1)?.split(".").at(-1)?.toLowerCase() ?? "";
  return (CHAT_IMPORT_EXTENSIONS as readonly string[]).includes(extension);
}

/** Chat exports only, in path order, so a folder imports the same way every time. */
export function chatImportOrder<T extends { path: string }>(entries: T[]): T[] {
  return entries
    .filter(({ path }) => isChatImportName(path))
    .sort((a, b) => a.path.localeCompare(b.path));
}
