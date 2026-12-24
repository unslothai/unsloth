// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Import-free so node:test can load it.

export type ImportableApp<Source extends string> = {
  source: Source;
  chats: number;
};

/** Apps worth offering on the first page: found here, holding chats, and never imported before. */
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
