// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type SlowMediaRows = Readonly<Record<string, boolean>>;

let last: { key: string; rows: SlowMediaRows } = { key: "[]", rows: {} };

/** Equal input, same object. */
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
