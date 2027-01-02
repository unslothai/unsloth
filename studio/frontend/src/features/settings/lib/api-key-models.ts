// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ApiKey, ApiKeyAccess } from "../api/api-keys";

export type KeyModelRow = {
  id: string;
  loaded: boolean;
  aliasFor?: string;
  /** Allowed earlier, but this server no longer lists it. */
  missing?: boolean;
};

// The other tasks have no route an inference only key may call.
const KEY_TASKS = new Set(["text-generation", "text-to-speech"]);

export function keyModelsFromCatalog(body: unknown): KeyModelRow[] {
  const data = (body as { data?: unknown } | null)?.data;
  if (!Array.isArray(data)) return [];
  const rows = new Map<string, KeyModelRow>();
  for (const entry of data) {
    if (typeof entry?.id !== "string" || !entry.id) continue;
    if (typeof entry.task === "string" && !KEY_TASKS.has(entry.task)) continue;
    const key = entry.id.toLowerCase();
    if (rows.has(key)) continue;
    rows.set(key, {
      id: entry.id,
      loaded: entry.loaded === true,
      ...(typeof entry.alias_for === "string" && { aliasFor: entry.alias_for }),
    });
  }
  return [...rows.values()];
}

/** Saved names the server no longer lists come first, so they can still be unticked. */
export function keyModelRows(
  listed: readonly KeyModelRow[],
  saved: readonly string[],
): KeyModelRow[] {
  const known = new Set(listed.map((row) => row.id.toLowerCase()));
  return [
    ...saved
      .filter((id) => !known.has(id.toLowerCase()))
      .map((id) => ({ id, loaded: false, missing: true })),
    ...listed,
  ];
}

export function searchKeyModels(
  rows: readonly KeyModelRow[],
  query: string,
): KeyModelRow[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  return rows.filter((row) => {
    const text = `${row.id} ${row.aliasFor ?? ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
}

/** Ticks or unticks `ids`, keeping the rest. Names match without case, as the server does. */
export function tickKeyModels(
  selected: readonly string[],
  ids: readonly string[],
  on: boolean,
): string[] {
  const changed = new Set(ids.map((id) => id.toLowerCase()));
  const kept = selected.filter((id) => !changed.has(id.toLowerCase()));
  return on ? [...kept, ...ids] : kept;
}

export type KeyModelsChange = {
  allowed_models: string[] | null;
  access?: ApiKeyAccess;
};

/** Null when there is nothing to save. */
export function keyModelsChange(
  key: Pick<ApiKey, "access" | "allowed_models">,
  selected: readonly string[] | null,
): KeyModelsChange | null {
  if (selected === null) {
    return key.allowed_models ? { allowed_models: null } : null;
  }
  return {
    allowed_models: [...selected],
    // A full access key can load any model, so the limit narrows it. It may still switch between its own.
    ...((key.access ?? "full") === "full" && {
      access: "inference_switch" as const,
    }),
  };
}
