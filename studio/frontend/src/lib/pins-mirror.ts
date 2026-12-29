// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  accountTransitionPending,
  BROWSER_ACCOUNT_KEY,
  sameBrowserAccount,
} from "./account-transition.ts";
import { isBackendDownForDesktopUpdate } from "./desktop-update-activity.ts";

export type PinList = "pinned" | "connected" | "embedding";
type ServerPins = Partial<Record<PinList, string[] | null>>;

const URL = "/api/settings/pinned-models";
const SYNC_KEY = "unsloth_pins_sync";
const POLL_INTERVAL_MS = 30_000;
const STORAGE_KEYS: Record<PinList, string> = {
  pinned: "unsloth_pinned_models",
  connected: "unsloth_pinned_connected_models",
  embedding: "unsloth_embedding_pins",
};
const LISTS = Object.keys(STORAGE_KEYS) as PinList[];

interface SyncRecord {
  /** This browser's own pins were added to the account's once. */
  merged: boolean;
  /** Grows with every edit in any tab, so a reply can tell it is out of date. */
  edits: number;
  /** Pins added, removed or moved here that the server has not confirmed. */
  unsent: Partial<Record<PinList, string[]>>;
}

const restorers: Partial<Record<PinList, () => void>> = {};
let started = false;
let running: Promise<void> | null = null;
// Stand-ins for when storage refuses a write.
let unsavedRecord: SyncRecord | null = null;
let unsavedIds: Partial<Record<PinList, string[]>> = {};

const isStrings = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((v) => typeof v === "string");

const sameIds = (a: readonly string[], b: readonly string[]): boolean =>
  a.length === b.length && a.every((id, index) => id === b[index]);

function readRecord(): SyncRecord {
  if (unsavedRecord) return structuredClone(unsavedRecord);
  let saved: Partial<SyncRecord> | null = null;
  try {
    saved = JSON.parse(localStorage.getItem(SYNC_KEY) ?? "null");
  } catch {
    // Unreadable: merge again.
  }
  const unsent: SyncRecord["unsent"] = {};
  for (const list of LISTS) {
    const ids = saved?.unsent?.[list];
    if (isStrings(ids) && ids.length > 0) unsent[list] = ids;
  }
  return {
    merged: saved?.merged === true,
    edits: typeof saved?.edits === "number" ? saved.edits : 0,
    unsent,
  };
}

function writeRecord(record: SyncRecord): void {
  try {
    localStorage.setItem(SYNC_KEY, JSON.stringify(record));
    unsavedRecord = null;
  } catch {
    unsavedRecord = record;
  }
}

function readIds(list: PinList): string[] | null {
  const unsaved = unsavedIds[list];
  if (unsaved) return unsaved;
  try {
    const parsed: unknown = JSON.parse(
      localStorage.getItem(STORAGE_KEYS[list]) ?? "null",
    );
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : null;
  } catch {
    return null;
  }
}

function writeIds(list: PinList, ids: readonly string[]): boolean {
  try {
    localStorage.setItem(STORAGE_KEYS[list], JSON.stringify(ids));
    delete unsavedIds[list];
    return true;
  } catch {
    return false;
  }
}

/** The pins an edit added, removed or moved. */
function changedPins(
  before: readonly string[],
  after: readonly string[],
): string[] {
  const added = after.filter((id) => !before.includes(id));
  const removed = before.filter((id) => !after.includes(id));
  const was = before.filter((id) => after.includes(id));
  const now = after.filter((id) => before.includes(id));
  const at = was.findIndex((id, index) => id !== now[index]);
  if (at < 0) return [...added, ...removed];
  const single = [now[at], was[at]].find((moved) =>
    sameIds(
      was.filter((id) => id !== moved),
      now.filter((id) => id !== moved),
    ),
  );
  return [...added, ...removed, ...(single ? [single] : now.slice(at))];
}

async function request(init?: RequestInit): Promise<Response> {
  // Lazy so stores import where there is no auth module.
  const { authFetch } = await import("@/features/auth");
  return authFetch(URL, init);
}

export function onPinsRestored(list: PinList, restore: () => void): void {
  restorers[list] = restore;
}

/** Records what an edit changed, so a browser with an old list cannot undo other devices' pins. */
export function mirrorPins(list: PinList, ids: readonly string[]): void {
  const changed = changedPins(readIds(list) ?? [], ids);
  const saved = writeIds(list, ids);
  if (!saved) unsavedIds[list] = [...ids];
  if (changed.length === 0) return;
  const record = readRecord();
  record.edits += 1;
  record.unsent[list] = [
    ...new Set([...(record.unsent[list] ?? []), ...changed]),
  ];
  // An edit no other tab can read stays with this tab.
  if (saved) writeRecord(record);
  else unsavedRecord = record;
  if (started) void syncPins();
}

function applyServerPins(server: ServerPins): void {
  for (const list of LISTS) {
    const remote = server[list];
    if (!isStrings(remote) || sameIds(remote, readIds(list) ?? [])) continue;
    if (writeIds(list, remote)) restorers[list]?.();
  }
}

/** Marks this browser's own pins as unsent where the account has not had them yet. */
function markLocalPins(record: SyncRecord, server: ServerPins): void {
  for (const list of LISTS) {
    const remote = server[list];
    if (record.merged && remote != null) continue;
    const own = (readIds(list) ?? []).filter((id) => !remote?.includes(id));
    if (own.length > 0) record.unsent[list] = own;
  }
  record.merged = true;
}

async function runSync(): Promise<void> {
  const account = localStorage.getItem(BROWSER_ACCOUNT_KEY);
  let refused = false;
  for (;;) {
    const sent = readRecord();
    const edited = LISTS.filter((list) => sent.unsent[list]);
    const body = Object.fromEntries(
      edited.map((list) => [
        list,
        { ids: readIds(list) ?? [], changed: sent.unsent[list] },
      ]),
    );
    let server: ServerPins | null = null;
    try {
      const res = await request(
        edited.length > 0
          ? {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(body),
            }
          : undefined,
      );
      if (res.ok) server = await res.json();
      // Refused for good, so drop the edits instead of resending them forever.
      else if (edited.length === 0 || res.status !== 422) return;
      else {
        refused = true;
        console.warn("The server refused this browser's pinned models");
      }
    } catch {
      return;
    }
    if (accountTransitionPending() || !sameBrowserAccount(account, localStorage))
      return;
    const record = readRecord();
    if (record.edits !== sent.edits) continue;
    record.unsent = {};
    // Marking refused pins again would loop.
    if (server && !(refused && record.merged)) markLocalPins(record, server);
    writeRecord(record);
    if (!server || Object.keys(record.unsent).length > 0) continue;
    applyServerPins(server);
    return;
  }
}

/** Sends unsent edits, then takes the account's lists. A failure keeps the edits for the next call. */
export function syncPins(): Promise<void> {
  started = true;
  running ??= runSync().finally(() => {
    running = null;
  });
  return running;
}

export function startPinsSync(): () => void {
  const sync = () => {
    if (document.visibilityState !== "visible") return;
    if (!isBackendDownForDesktopUpdate()) void syncPins();
  };
  const timer = window.setInterval(sync, POLL_INTERVAL_MS);
  window.addEventListener("focus", sync);
  window.addEventListener("online", sync);
  document.addEventListener("visibilitychange", sync);
  sync();
  return () => {
    window.clearInterval(timer);
    window.removeEventListener("focus", sync);
    window.removeEventListener("online", sync);
    document.removeEventListener("visibilitychange", sync);
  };
}

export function resetPinsMirrorForTests(): void {
  started = false;
  running = null;
  unsavedRecord = null;
  unsavedIds = {};
}
