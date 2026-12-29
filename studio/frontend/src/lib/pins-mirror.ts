// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  accountTransitionPending,
  BROWSER_ACCOUNT_KEY,
  sameBrowserAccount,
} from "./account-transition.ts";
import { isBackendDownForDesktopUpdate } from "./desktop-update-activity.ts";
import { createNavigationNonce } from "./navigation-nonce.ts";

export type PinList = "pinned" | "connected" | "embedding";
type ServerPins = Partial<Record<PinList, string[] | null>>;

interface PinEdit {
  /** The server applies each id once, so a resend after a lost reply is harmless. */
  id: string;
  list: PinList;
  kind: "add" | "remove" | "move";
  pin: string;
}

interface SyncRecord {
  /** This browser's own pins were added to the account's once. */
  merged: boolean;
  /** Edits the server has not confirmed, oldest first. */
  edits: PinEdit[];
}

const URL = "/api/settings/pinned-models";
const SYNC_KEY = "unsloth_pins_sync";
const POLL_INTERVAL_MS = 30_000;
// The server's limits for one request.
const MAX_EDITS = 256;
const MAX_ORDER = 1024;
const STORAGE_KEYS: Record<PinList, string> = {
  pinned: "unsloth_pinned_models",
  connected: "unsloth_pinned_connected_models",
  embedding: "unsloth_embedding_pins",
};
const LISTS = Object.keys(STORAGE_KEYS) as PinList[];

const restorers: Partial<Record<PinList, () => void>> = {};
let started = false;
let running: Promise<void> | null = null;
// What storage refused to keep, held by this tab alone.
let mergedHere = false;
let unsavedEdits: PinEdit[] = [];
let finished = new Set<string>();

const isStrings = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((v) => typeof v === "string");

const sameIds = (a: readonly string[], b: readonly string[]): boolean =>
  a.length === b.length && a.every((id, index) => id === b[index]);

function readSaved(): SyncRecord {
  try {
    const saved = JSON.parse(localStorage.getItem(SYNC_KEY) ?? "null");
    return {
      merged: saved?.merged === true,
      edits: Array.isArray(saved?.edits) ? saved.edits : [],
    };
  } catch {
    // Unreadable: merge again.
    return { merged: false, edits: [] };
  }
}

function readRecord(): SyncRecord {
  const saved = readSaved();
  return {
    merged: saved.merged || mergedHere,
    edits: [...saved.edits, ...unsavedEdits].filter(
      (edit) => !finished.has(edit.id),
    ),
  };
}

function save(record: SyncRecord): boolean {
  try {
    localStorage.setItem(SYNC_KEY, JSON.stringify(record));
    return true;
  } catch {
    return false;
  }
}

function queueEdits(edits: PinEdit[]): void {
  const saved = readSaved();
  if (!save({ ...saved, edits: [...saved.edits, ...edits] }))
    unsavedEdits.push(...edits);
}

function finishEdits(edits: readonly PinEdit[]): void {
  for (const edit of edits) finished.add(edit.id);
  const saved = readSaved();
  save({
    ...saved,
    edits: saved.edits.filter((edit) => !finished.has(edit.id)),
  });
}

function readIds(list: PinList): string[] | null {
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
    return true;
  } catch {
    return false;
  }
}

const newEdit = (
  list: PinList,
  kind: PinEdit["kind"],
  pin: string,
): PinEdit => ({ id: createNavigationNonce(), list, kind, pin });

/** The fewest pins whose move turns one order of the same pins into another. */
function movedPins(was: readonly string[], now: readonly string[]): string[] {
  // Pins outside the longest run that kept its order have moved.
  const at = now.map((pin) => was.indexOf(pin));
  const run = at.map(() => 1);
  for (let i = at.length - 1; i >= 0; i--) {
    for (let j = i + 1; j < at.length; j++) {
      if (at[j] > at[i]) run[i] = Math.max(run[i], run[j] + 1);
    }
  }
  let left = Math.max(0, ...run);
  let last = -1;
  return now.filter((_, i) => {
    if (run[i] !== left || at[i] < last) return true;
    left -= 1;
    last = at[i];
    return false;
  });
}

function editsBetween(
  list: PinList,
  before: readonly string[],
  after: readonly string[],
): PinEdit[] {
  const removed = before.filter((pin) => !after.includes(pin));
  const moved = movedPins(
    before.filter((pin) => after.includes(pin)),
    after.filter((pin) => before.includes(pin)),
  );
  return [
    ...removed.map((pin) => newEdit(list, "remove", pin)),
    ...after.flatMap((pin) =>
      before.includes(pin)
        ? moved.includes(pin)
          ? [newEdit(list, "move", pin)]
          : []
        : [newEdit(list, "add", pin)],
    ),
  ];
}

/** Same rules as _apply_pin_edits in routes/settings.py. */
function applyEdits(
  stored: readonly string[],
  order: readonly string[],
  edits: readonly PinEdit[],
): string[] {
  let pins = [...stored];
  for (const { kind, pin } of edits) {
    if (kind === "add" ? pins.includes(pin) : !pins.includes(pin)) continue;
    pins = pins.filter((id) => id !== pin);
    if (kind === "remove") continue;
    const previous = order
      .slice(0, Math.max(0, order.indexOf(pin)))
      .reverse()
      .find((id) => pins.includes(id));
    pins.splice(previous === undefined ? 0 : pins.indexOf(previous) + 1, 0, pin);
  }
  return pins;
}

async function request(init?: RequestInit): Promise<Response> {
  // Lazy so stores import where there is no auth module.
  const { authFetch } = await import("@/features/auth");
  return authFetch(URL, init);
}

export function onPinsRestored(list: PinList, restore: () => void): void {
  restorers[list] = restore;
}

/** Queues an edit for the server. `before` is the list the user saw. */
export function mirrorPins(
  list: PinList,
  before: readonly string[],
  after: readonly string[],
): void {
  const edits = editsBetween(list, before, after);
  if (edits.length === 0) return;
  queueEdits(edits);
  if (started) void syncPins();
}

/** Saves an edit onto the stored list, which another tab may have changed since `before`. Returns the list to show. */
export function savePins(
  list: PinList,
  before: readonly string[],
  after: readonly string[],
): string[] {
  const stored = readIds(list) ?? before;
  const merged = sameIds(stored, before)
    ? [...after]
    : applyEdits(stored, after, editsBetween(list, before, after));
  const saved = writeIds(list, merged);
  mirrorPins(list, before, after);
  return saved ? merged : [...after];
}

function applyServerPins(server: ServerPins): void {
  for (const list of LISTS) {
    const remote = server[list];
    if (!isStrings(remote) || sameIds(remote, readIds(list) ?? [])) continue;
    if (writeIds(list, remote)) restorers[list]?.();
  }
}

/** Queues this browser's own pins where the account has not had them yet. */
function queueLocalPins(merged: boolean, server: ServerPins): void {
  const own = LISTS.flatMap((list) => {
    const remote = server[list];
    if (merged && remote != null) return [];
    return (readIds(list) ?? [])
      .filter((pin) => !remote?.includes(pin))
      .map((pin) => newEdit(list, "add", pin));
  });
  mergedHere = true;
  save({ ...readSaved(), merged: true });
  if (own.length > 0) queueEdits(own);
}

/** One list per request, so a refusal cannot take another list's edits with it. */
function nextEdits(edits: readonly PinEdit[]): PinEdit[] {
  return edits
    .filter((edit) => edit.list === edits[0].list)
    .slice(0, MAX_EDITS);
}

async function runSync(): Promise<void> {
  const account = localStorage.getItem(BROWSER_ACCOUNT_KEY);
  let refused = false;
  for (;;) {
    const sent = nextEdits(readRecord().edits);
    const shown = JSON.stringify(LISTS.map(readIds));
    let server: ServerPins | null = null;
    try {
      const res = await request(
        sent.length > 0
          ? {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                list: sent[0].list,
                order: (readIds(sent[0].list) ?? []).slice(0, MAX_ORDER),
                edits: sent.map(({ id, kind, pin }) => ({ id, kind, pin })),
              }),
            }
          : undefined,
      );
      if (res.ok) server = await res.json();
      // Refused for good, so drop the edits instead of resending them forever.
      else if (sent.length === 0 || res.status !== 422) return;
      else {
        refused = true;
        console.warn("The server refused this browser's pinned models");
      }
    } catch {
      return;
    }
    if (accountTransitionPending() || !sameBrowserAccount(account, localStorage))
      return;
    if (sent.length > 0) finishEdits(sent);
    const { merged, edits } = readRecord();
    // An edit made meanwhile, here or in another tab, makes this reply old.
    if (!server || edits.length > 0) continue;
    if (shown !== JSON.stringify(LISTS.map(readIds))) continue;
    // Queueing refused pins again would loop.
    if (!(refused && merged)) queueLocalPins(merged, server);
    if (readRecord().edits.length > 0) continue;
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
  mergedHere = false;
  unsavedEdits = [];
  finished = new Set();
}
