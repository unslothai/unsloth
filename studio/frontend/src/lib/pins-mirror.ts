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
  /** Orders edits from every tab. */
  at: number;
}

const URL = "/api/settings/pinned-models";
// One key per unconfirmed edit: tabs writing at once would overwrite a shared list.
const EDIT_PREFIX = "unsloth_pin_edit:";
// Set once this browser's own pins are queued for the account.
const MERGED_KEY = "unsloth_pins_merged";
const POLL_INTERVAL_MS = 30_000;
// The server's limits for one request.
const MAX_EDITS = 1024;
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
let lastEditAt = 0;
// What storage refused to keep, held by this tab alone.
let unsavedEdits: PinEdit[] = [];

const isStrings = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((v) => typeof v === "string");

const sameIds = (a: readonly string[], b: readonly string[]): boolean =>
  a.length === b.length && a.every((id, index) => id === b[index]);

function isEdit(value: unknown): value is PinEdit {
  const edit = value as Partial<PinEdit> | null;
  return (
    typeof edit?.id === "string" &&
    typeof edit.pin === "string" &&
    typeof edit.at === "number" &&
    LISTS.includes(edit.list as PinList) &&
    ["add", "remove", "move"].includes(edit.kind as string)
  );
}

/** Edits the server has not confirmed, from every tab, oldest first. */
function readEdits(): PinEdit[] {
  const edits: unknown[] = [...unsavedEdits];
  for (let index = 0; index < localStorage.length; index++) {
    const key = localStorage.key(index);
    if (!key?.startsWith(EDIT_PREFIX)) continue;
    try {
      edits.push(JSON.parse(localStorage.getItem(key) ?? "null"));
    } catch {
      // Skip an unreadable entry.
    }
  }
  return edits.filter(isEdit).sort((a, b) => a.at - b.at);
}

function queueEdits(edits: readonly PinEdit[]): void {
  for (const edit of edits) {
    try {
      localStorage.setItem(EDIT_PREFIX + edit.id, JSON.stringify(edit));
    } catch {
      unsavedEdits.push(edit);
    }
  }
}

function finishEdits(edits: readonly PinEdit[]): void {
  const ids = new Set(edits.map((edit) => edit.id));
  unsavedEdits = unsavedEdits.filter((edit) => !ids.has(edit.id));
  for (const id of ids) localStorage.removeItem(EDIT_PREFIX + id);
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

function newEdit(list: PinList, kind: PinEdit["kind"], pin: string): PinEdit {
  // Keeps edits made within one millisecond in order.
  lastEditAt = Math.max(Date.now(), lastEditAt + 0.001);
  return { id: createNavigationNonce(), list, kind, pin, at: lastEditAt };
}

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
  const pins = new Set(stored);
  const placed = new Set<string>();
  for (const { kind, pin } of edits) {
    if (kind === "remove") {
      pins.delete(pin);
      placed.delete(pin);
    } else if (pins.has(pin) === (kind === "move")) {
      pins.add(pin);
      placed.add(pin);
    }
  }
  const result = [...pins].filter((pin) => !placed.has(pin));
  order.forEach((pin, index) => {
    if (!placed.has(pin)) return;
    const previous = order
      .slice(0, index)
      .reverse()
      .find((id) => result.includes(id));
    result.splice(
      previous === undefined ? 0 : result.indexOf(previous) + 1,
      0,
      pin,
    );
  });
  return result;
}

async function request(init?: RequestInit): Promise<Response> {
  // Lazy so stores import where there is no auth module.
  const { authFetch } = await import("@/features/auth");
  return authFetch(URL, init);
}

export function onPinsRestored(list: PinList, restore: () => void): void {
  restorers[list] = restore;
}

/**
 * Queues this browser's own pins once, as edits so a resend is as harmless as any other's.
 * The account keeps what it has: adding a pin that is there does nothing.
 */
function queueOwnPins(own: Partial<Record<PinList, readonly string[]>> = {}): void {
  try {
    if (localStorage.getItem(MERGED_KEY)) return;
    localStorage.setItem(MERGED_KEY, "1");
  } catch {
    // Without the mark, every load would bring back pins removed elsewhere.
    return;
  }
  for (const list of LISTS) queuePins(list, own[list] ?? readIds(list) ?? []);
}

function queuePins(list: PinList, pins: readonly string[]): void {
  queueEdits(pins.map((pin) => newEdit(list, "add", pin)));
}

/** Queues an edit for the server. `before` is the list the user saw. */
export function mirrorPins(
  list: PinList,
  before: readonly string[],
  after: readonly string[],
): void {
  // First, so the edit is the newer one.
  queueOwnPins({ [list]: before });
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

/** One list per request, so a refusal cannot take another list's edits with it. */
function nextEdits(edits: readonly PinEdit[]): PinEdit[] {
  return edits
    .filter((edit) => edit.list === edits[0].list)
    .slice(0, MAX_EDITS);
}

async function runSync(): Promise<void> {
  const account = localStorage.getItem(BROWSER_ACCOUNT_KEY);
  let refused = false;
  queueOwnPins();
  for (;;) {
    const sent = nextEdits(readEdits());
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
    finishEdits(sent);
    // An edit made meanwhile, here or in another tab, makes this reply old.
    if (!server || readEdits().length > 0) continue;
    if (shown !== JSON.stringify(LISTS.map(readIds))) continue;
    // A server that lost its lists gets them back, unless it has just refused them.
    for (const list of refused ? [] : LISTS)
      if (server[list] == null) queuePins(list, readIds(list) ?? []);
    if (readEdits().length > 0) continue;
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
  unsavedEdits = [];
}
