// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Relative with .ts: the node tests import this file and cannot resolve @/.
import { accountDatabaseName } from "../../../lib/account-transition.ts";

export const PENDING_SECTIONS = [
  "scale",
  "browser",
  "chat",
  "plusMenu",
  "agentMenu",
  "material",
  "timeFormat",
  "spellcheck",
  "globalSystemPrompt",
  "characters",
] as const;

export type PendingSection = (typeof PENDING_SECTIONS)[number];
// true: the whole section; a list: only those fields.
export type PendingFields = true | string[];
export type Pending = Record<PendingSection, PendingFields | false>;

const pendingKey = () => accountDatabaseName("unsloth_client_prefs_pending");

export function readPending(): Pending {
  let saved: Record<string, unknown> | null = null;
  try {
    saved = JSON.parse(localStorage.getItem(pendingKey()) ?? "{}");
  } catch {
    // nothing pending
  }
  return Object.fromEntries(
    PENDING_SECTIONS.map((section) => {
      const value = saved?.[section];
      const fields =
        Array.isArray(value) && value.every((key) => typeof key === "string");
      return [section, value === true || fields ? value : false];
    }),
  ) as Pending;
}

export function writePending(pending: Pending): void {
  try {
    if (Object.values(pending).some((value) => value !== false)) {
      localStorage.setItem(pendingKey(), JSON.stringify(pending));
    } else {
      localStorage.removeItem(pendingKey());
    }
  } catch {
  }
}

export function addPending(
  pending: PendingFields | false,
  fields: PendingFields,
): PendingFields {
  if (pending === true || fields === true) return true;
  return [...new Set([...(pending || []), ...fields])];
}

// Re-read first: other tabs of this account share the marker.
export function markPending(
  sections: readonly PendingSection[],
  value: PendingFields | false,
): void {
  const pending = readPending();
  for (const section of sections) {
    pending[section] = value === false ? false : addPending(pending[section], value);
  }
  writePending(pending);
}

// A whole-section mark outlives a field list sent from it; a list loses only the sent fields.
export function clearSent(sent: Partial<Record<PendingSection, PendingFields>>): void {
  const pending = readPending();
  for (const [section, fields] of Object.entries(sent) as [PendingSection, PendingFields][]) {
    const left = pending[section];
    if (fields === true || left === false) pending[section] = false;
    else if (left !== true) {
      const rest = left.filter((key) => !fields.includes(key));
      pending[section] = rest.length > 0 ? rest : false;
    }
  }
  writePending(pending);
}

let forced: { section: PendingSection; fields: string[] } | null = null;

// For a reset: these fields are sent even if this window already had their new values.
export function forcePending(
  section: PendingSection,
  fields: string[],
  change: () => void,
): void {
  forced = { section, fields };
  try {
    change();
  } finally {
    forced = null;
  }
}

export function forcedFields(section: PendingSection): string[] | false {
  return forced?.section === section ? forced.fields : false;
}
