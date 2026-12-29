// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The server owns the pin lists and this browser's copies are a cache of them. Edits
// wait in a queue until the server confirms them; the cache is only replaced when it is empty.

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
  /** The server skips an id it has applied, so a resend after a lost reply is harmless. */
  id: string;
  list: PinList;
  kind: "add" | "remove" | "move";
  pin: string;
  /** Orders the queue, which every tab writes to. */
  at: number;
}

const URL = "/api/settings/pinned-models";
// One key per edit: tabs writing at once would overwrite a shared list.
const EDIT_PREFIX = "unsloth_pin_edit:";
// Set once the pins this browser had before syncing are queued.
const MERGED_KEY = "unsloth_pins_merged";
const POLL_INTERVAL_MS = 30_000;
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
// Edits storage refused to keep.
let unsavedEdits: PinEdit[] = [];

function readEdits(): PinEdit[] {
  const edits = [...unsavedEdits];
  for (let index = 0; index < localStorage.length; index++) {
    const key = localStorage.key(index);
    // Another tab may finish an edit while this reads.
    const saved = key?.startsWith(EDIT_PREFIX) && localStorage.getItem(key);
    if (saved) edits.push(JSON.parse(saved));
  }
  return edits.sort((a, b) => a.at - b.at);
}

function queueEdits(
  list: PinList,
  kind: PinEdit["kind"],
  pins: readonly string[],
): void {
  for (const pin of pins) {
    // Keeps edits made within one millisecond in order.
    lastEditAt = Math.max(Date.now(), lastEditAt + 0.001);
    const id = createNavigationNonce();
    const edit: PinEdit = { id, list, kind, pin, at: lastEditAt };
    try {
      localStorage.setItem(EDIT_PREFIX + id, JSON.stringify(edit));
    } catch {
      unsavedEdits.push(edit);
    }
  }
}

function finishEdits(edits: readonly PinEdit[]): void {
  unsavedEdits = unsavedEdits.filter((edit) => !edits.includes(edit));
  for (const { id } of edits) localStorage.removeItem(EDIT_PREFIX + id);
}

function readLocal(list: PinList): string[] {
  try {
    const parsed: unknown = JSON.parse(
      localStorage.getItem(STORAGE_KEYS[list]) ?? "[]",
    );
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : [];
  } catch {
    return [];
  }
}

/** Queues the pins this browser had before syncing. Adding one the account has does nothing. */
function queueOwnPins(): void {
  try {
    if (localStorage.getItem(MERGED_KEY)) return;
    localStorage.setItem(MERGED_KEY, "1");
  } catch {
    // Without the mark, every load would bring back pins removed elsewhere.
    return;
  }
  for (const list of LISTS) queueEdits(list, "add", readLocal(list));
}

async function request(init?: RequestInit): Promise<Response> {
  // Lazy so stores import where there is no auth module.
  const { authFetch } = await import("@/features/auth");
  return authFetch(URL, init);
}

export function onPinsRestored(list: PinList, restore: () => void): void {
  restorers[list] = restore;
}

/** Queues what an edit changed. Call it before the browser's copy is written. */
export function mirrorPins(
  list: PinList,
  before: readonly string[],
  after: readonly string[],
): void {
  queueOwnPins();
  const was = before.filter((pin) => after.includes(pin));
  const now = after.filter((pin) => before.includes(pin));
  // The server places moved pins by this browser's order, so the whole stretch that changed can go.
  let start = 0;
  let end = now.length;
  while (start < end && was[start] === now[start]) start++;
  while (end > start && was[end - 1] === now[end - 1]) end--;
  queueEdits(list, "remove", before.filter((pin) => !after.includes(pin)));
  queueEdits(list, "add", after.filter((pin) => !before.includes(pin)));
  queueEdits(list, "move", now.slice(start, end));
  // Later, once the caller has written the order that goes with the edit.
  if (started) queueMicrotask(() => void syncPins());
}

function applyServerPins(server: ServerPins): void {
  for (const list of LISTS) {
    const remote = server[list];
    const local = readLocal(list);
    if (remote == null) {
      // A server that lost its lists gets them back on the next sync.
      queueEdits(list, "add", local);
      continue;
    }
    if (JSON.stringify(remote) === JSON.stringify(local)) continue;
    try {
      localStorage.setItem(STORAGE_KEYS[list], JSON.stringify(remote));
    } catch {
      continue;
    }
    restorers[list]?.();
  }
}

async function runSync(): Promise<void> {
  const account = localStorage.getItem(BROWSER_ACCOUNT_KEY);
  queueOwnPins();
  for (;;) {
    const queued = readEdits();
    // One list per request, so a refusal costs no other list its edits.
    const list = queued[0]?.list;
    const sent = queued.filter((edit) => edit.list === list);
    let res: Response;
    let server: ServerPins;
    try {
      res = await request(
        list && {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            list,
            order: readLocal(list),
            edits: sent.map(({ id, kind, pin }) => ({ id, kind, pin })),
          }),
        },
      );
      if (!res.ok && res.status !== 422) return;
      server = await res.json();
    } catch {
      return;
    }
    if (accountTransitionPending() || !sameBrowserAccount(account, localStorage))
      return;
    finishEdits(sent);
    // A refused edit would be refused again, so it is dropped.
    if (!res.ok) console.warn("The server refused this browser's pinned models");
    if (!res.ok || readEdits().length > 0) continue;
    applyServerPins(server);
    return;
  }
}

/** Sends the queue, then takes the account's lists. A failure keeps the queue for the next call. */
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
