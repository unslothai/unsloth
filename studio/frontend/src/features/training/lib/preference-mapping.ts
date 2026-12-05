// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DatasetManualMapping } from "../types/config";

export const PREFERENCE_ROLES = ["prompt", "chosen", "rejected"] as const;
export type PreferenceRole = (typeof PREFERENCE_ROLES)[number];

const PREFERENCE_ALIASES: Record<PreferenceRole, readonly string[]> = {
  prompt: [
    "prompt",
    "question",
    "query",
    "instruction",
    "input",
    "context",
  ],
  chosen: [
    "chosen",
    "chosen_response",
    "accepted",
    "positive",
    "preferred",
    "winner",
    "good",
  ],
  rejected: [
    "rejected",
    "rejected_response",
    "unaccepted",
    "negative",
    "dispreferred",
    "loser",
    "bad",
  ],
};

function normalizeColumn(column: string): string {
  return column.trim().toLowerCase();
}

function isPreferenceRole(role: string): role is PreferenceRole {
  return PREFERENCE_ROLES.some((candidate) => candidate === role);
}

/** Accept the backend's column -> role shape, and tolerate role -> column suggestions. */
function suggestionEntries(
  suggested: DatasetManualMapping | null | undefined,
  columns: readonly string[],
): DatasetManualMapping {
  if (!suggested) return {};
  const columnNames = new Set(columns.map(normalizeColumn));
  const entries = Object.entries(suggested);
  const looksReversed = entries.some(
    ([key, value]) =>
      isPreferenceRole(normalizeColumn(key)) && columnNames.has(normalizeColumn(value)),
  );
  if (!looksReversed) return suggested;

  const result: DatasetManualMapping = {};
  for (const [role, column] of entries) {
    if (isPreferenceRole(normalizeColumn(role)) && columnNames.has(normalizeColumn(column))) {
      result[column] = normalizeColumn(role);
    }
  }
  return result;
}

/**
 * Keep explicit choices, fill gaps from backend suggestions, then use conservative
 * aliases. A column can fill only one preference role.
 */
export function derivePreferenceMapping(
  columns: readonly string[],
  suggestedMapping?: DatasetManualMapping | null,
  currentMapping?: DatasetManualMapping | null,
): DatasetManualMapping {
  const available = new Map(columns.map((column) => [normalizeColumn(column), column]));
  const used = new Set<string>();
  const result: DatasetManualMapping = {};
  const suggestions = suggestionEntries(suggestedMapping, columns);
  const current = currentMapping ?? {};

  const assign = (role: PreferenceRole, requestedColumn: string | undefined) => {
    if (!requestedColumn) return;
    const normalized = normalizeColumn(requestedColumn);
    const column = available.get(normalized);
    if (!column || used.has(normalized)) return;
    used.add(normalized);
    result[column] = role;
  };

  for (const role of PREFERENCE_ROLES) {
    const currentColumn = Object.entries(current).find(
      ([column, value]) => value === role && available.has(normalizeColumn(column)),
    )?.[0];
    assign(role, currentColumn);
  }
  for (const role of PREFERENCE_ROLES) {
    if (Object.values(result).includes(role)) continue;
    const suggestedColumn = Object.entries(suggestions).find(
      ([column, value]) =>
        value === role && available.has(normalizeColumn(column)) && !used.has(normalizeColumn(column)),
    )?.[0];
    assign(role, suggestedColumn);
  }
  for (const role of PREFERENCE_ROLES) {
    if (Object.values(result).includes(role)) continue;
    const alias = PREFERENCE_ALIASES[role].find((candidate) => {
      const normalized = normalizeColumn(candidate);
      return available.has(normalized) && !used.has(normalized);
    });
    assign(role, alias);
  }
  return result;
}

export function isPreferenceMappingComplete(
  mapping: DatasetManualMapping,
  columns?: readonly string[],
): boolean {
  const allowedColumns = columns ? new Set(columns.map(normalizeColumn)) : null;
  const assigned = new Map<string, string>();
  const usedColumns = new Set<string>();
  for (const [column, role] of Object.entries(mapping)) {
    const normalizedColumn = normalizeColumn(column);
    if (!normalizedColumn || !isPreferenceRole(role)) continue;
    if (allowedColumns && !allowedColumns.has(normalizedColumn)) continue;
    if (usedColumns.has(normalizedColumn)) return false;
    if (assigned.has(role) && assigned.get(role) !== normalizedColumn) return false;
    assigned.set(role, normalizedColumn);
    usedColumns.add(normalizedColumn);
  }
  return PREFERENCE_ROLES.every((role) => assigned.has(role));
}

export function preferenceColumnForRole(
  mapping: DatasetManualMapping,
  role: PreferenceRole,
): string | undefined {
  return Object.entries(mapping).find(([, value]) => value === role)?.[0];
}
