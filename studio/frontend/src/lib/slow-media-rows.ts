// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Lowercased repo id -> whether the row is slow on this card. A row that is absent keeps the list's own rule. */
export type SlowMediaRows = Readonly<Record<string, boolean>>;

let last: { key: string; rows: SlowMediaRows } = { key: "[]", rows: {} };

/** `/api/system.slow_media_rows`. Equal answers return the same object, so a poll re-renders no row. */
export function normalizeSlowMediaRows(raw: unknown): SlowMediaRows {
  const entries =
    raw && typeof raw === "object" && !Array.isArray(raw)
      ? Object.entries(raw)
          .filter((entry): entry is [string, boolean] => typeof entry[1] === "boolean")
          .map(([id, slow]) => [id.trim().toLowerCase(), slow] as const)
      : [];
  const key = JSON.stringify(entries);
  if (key !== last.key) last = { key, rows: Object.fromEntries(entries) };
  return last.rows;
}
