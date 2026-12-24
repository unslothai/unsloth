// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Import-free so node:test can load it.

export type ImportableApp<Source extends string> = {
  source: Source;
  chats: number;
};

export function importableApps<Source extends string>(
  sources: readonly Source[],
  statuses: Partial<Record<Source, { chats: number } | null>>,
  lastImported: Partial<Record<Source, { lastImportedAt: number | null }>>,
): ImportableApp<Source>[] {
  return sources
    .filter((source) => !lastImported[source]?.lastImportedAt)
    .map((source) => ({ source, chats: statuses[source]?.chats ?? 0 }))
    .filter(({ chats }) => chats > 0);
}

/** The server answers 200 with warnings for chats it could not read. */
export function importOutcome(result: {
  newChats: number;
  messages: number;
  warnings: readonly string[];
}): "done" | "partial" | "failed" {
  if (result.warnings.length === 0) return "done";
  return result.newChats > 0 || result.messages > 0 ? "partial" : "failed";
}
