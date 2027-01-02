// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Relative: node tests cannot resolve @/.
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
// true means all fields.
export type PendingFields = true | string[];
export type Pending = Record<PendingSection, PendingFields | false>;
type StoredPending = Pending & {
  promptMigration?: boolean;
  resetAt?: number;
  resetRestoreId?: string;
};

export const RESET_PREFS = {
  scale: true,
  chat: true,
  timeFormat: true,
  spellcheck: true,
  material: true,
  globalSystemPrompt: true,
} as const;

const pendingKey = () => accountDatabaseName("unsloth_client_prefs_pending");

export function readPending(): StoredPending {
  let saved: Record<string, unknown> | null = null;
  try {
    saved = JSON.parse(localStorage.getItem(pendingKey()) ?? "{}");
  } catch {
    // nothing pending
  }
  const pending: StoredPending = Object.fromEntries(
    PENDING_SECTIONS.map((section) => {
      const value = saved?.[section];
      const fields =
        Array.isArray(value) && value.every((key) => typeof key === "string");
      return [section, value === true || fields ? value : false];
    }),
  ) as Pending;
  if (saved?.promptMigration === true && pending.globalSystemPrompt) pending.promptMigration = true;
  if (typeof saved?.resetAt === "number") pending.resetAt = saved.resetAt;
  if (typeof saved?.resetRestoreId === "string") pending.resetRestoreId = saved.resetRestoreId;
  return pending;
}

export function writePending(pending: StoredPending): void {
  try {
    if (PENDING_SECTIONS.some((section) => pending[section] !== false)) {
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

export function markPending(
  sections: readonly PendingSection[],
  value: PendingFields | false,
  migration = false,
): void {
  const pending = readPending();
  for (const section of sections) {
    if (section === "globalSystemPrompt") {
      if (!migration) delete pending.promptMigration;
      else if (!pending.globalSystemPrompt) pending.promptMigration = true;
    }
    pending[section] = value === false ? false : addPending(pending[section], value);
  }
  writePending(pending);
}

// A whole-section mark survives sending its field list.
export function clearSent(sent: Partial<Record<PendingSection, PendingFields>>, resetAt?: number): void {
  const pending = readPending();
  for (const [section, fields] of Object.entries(sent) as [PendingSection, PendingFields][]) {
    const left = pending[section];
    if (left === true && pending.resetAt !== undefined && pending.resetAt !== resetAt) continue;
    if (fields === true || left === false) pending[section] = false;
    else if (left !== true) {
      const rest = left.filter((key) => !fields.includes(key));
      pending[section] = rest.length > 0 ? rest : false;
    }
  }
  writePending(pending);
}

let forced: { section: PendingSection; fields: string[] } | null = null;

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
