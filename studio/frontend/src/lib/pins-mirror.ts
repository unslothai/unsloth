// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  accountTransitionPending,
  BROWSER_ACCOUNT_KEY,
  sameBrowserAccount,
} from "./account-transition.ts";
import { isBackendDownForDesktopUpdate } from "./desktop-update-activity.ts";

export type PinList = "pinned" | "connected" | "embedding";
type Pins = readonly string[] | null;

const URL = "/api/settings/pinned-models";
const POLL_INTERVAL_MS = 30_000;
const STORAGE_KEYS: Record<PinList, string> = {
  pinned: "unsloth_pinned_models",
  connected: "unsloth_pinned_connected_models",
  embedding: "unsloth_embedding_pins",
};
const LISTS = Object.keys(STORAGE_KEYS) as PinList[];
// The list both sides had after the last sync. What differs from it is unsent, reloads included.
const baseKey = (list: PinList) => `unsloth_pins_synced:${list}`;
// A change whose request failed, which the server may still have saved, so it is replayed first.
const sentKey = (list: PinList) => `unsloth_pins_sent:${list}`;

const restorers: Partial<Record<PinList, () => void>> = {};
let started = false;
let running: Promise<void> | null = null;
// What storage refused to keep, so its edits still reach the server.
const unsaved = new Map<string, readonly string[]>();

const samePins = (a: Pins, b: Pins): boolean =>
  a === b || (a !== null && b !== null && a.length === b.length &&
    a.every((id, i) => id === b[i]));

function read(key: string): Pins {
  const held = unsaved.get(key);
  if (held) return held;
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(key) ?? "null");
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : null;
  } catch {
    return null;
  }
}

function save(key: string, pins: readonly string[], previous?: Pins): boolean {
  if (previous && !unsaved.has(key) && samePins(previous, pins)) return true;
  try {
    localStorage.setItem(key, JSON.stringify(pins));
    unsaved.delete(key);
    return true;
  } catch {
    unsaved.set(key, pins);
    return false;
  }
}

/** Saves the list first: a stored base newer than its list would read as removals. */
function saveSynced(
  list: PinList,
  pins: readonly string[],
  base: readonly string[],
  previousPins: Pins,
  previousBase: Pins,
): boolean {
  if (save(STORAGE_KEYS[list], pins, previousPins)) {
    save(baseKey(list), base, previousBase);
    return true;
  }
  unsaved.set(baseKey(list), base);
  return false;
}

/** False while the browser refuses to store the list, until a later write or sync stores it. */
export function pinsStored(list: PinList): boolean {
  return !unsaved.has(STORAGE_KEYS[list]);
}

async function request(init?: RequestInit): Promise<Response> {
  // Lazy so stores import where there is no auth module.
  const { authFetch } = await import("@/features/auth");
  return authFetch(URL, init);
}

export function onPinsRestored(list: PinList, restore: () => void): void {
  restorers[list] = restore;
}

export function mirrorPins(list: PinList, pins: readonly string[]): boolean {
  const saved = save(STORAGE_KEYS[list], pins);
  if (!saved) unsaved.set(baseKey(list), read(baseKey(list)) ?? []);
  if (started) void syncPins();
  return saved;
}

async function runSync(): Promise<void> {
  const account = localStorage.getItem(BROWSER_ACCOUNT_KEY);
  for (let again = true; again; ) {
    again = false;
    const sent = LISTS.map((list) => {
      const base = read(baseKey(list));
      const replay = read(sentKey(list));
      return { list, pins: replay ?? read(STORAGE_KEYS[list]), base };
    });
    const changes = sent.flatMap(({ list, pins, base }) =>
      pins && !samePins(pins, base ?? [])
        ? [[list, { base: base ?? [], pins }] as const]
        : [],
    );
    let server: Partial<Record<PinList, Pins>>;
    try {
      const res = await request(
        changes.length > 0
          ? {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(Object.fromEntries(changes)),
            }
          : undefined,
      );
      if (!res.ok) throw new Error(String(res.status));
      server = await res.json();
    } catch {
      for (const [list, { pins }] of changes) save(sentKey(list), pins);
      return;
    }
    for (const { list, pins } of sent) {
      const replay = read(sentKey(list));
      if (replay === null || !samePins(replay, pins)) continue;
      unsaved.delete(sentKey(list));
      localStorage.removeItem(sentKey(list));
    }
    if (accountTransitionPending() || !sameBrowserAccount(account, localStorage))
      return;
    // Another tab synced meanwhile, so this reply may be older than what it stored.
    if (sent.some(({ list, base }) => !samePins(read(baseKey(list)), base))) {
      again = true;
      continue;
    }
    for (const { list, pins, base } of sent) {
      const remote = server[list];
      const now = read(STORAGE_KEYS[list]);
      const edited = !samePins(now, pins);
      if (!remote) {
        // A server that lost the list gets it back once there is no base.
        if (base !== null) {
          unsaved.delete(baseKey(list));
          localStorage.removeItem(baseKey(list));
        }
        again ||= edited || base !== null;
      } else if (edited) {
        // The reply covers only what was sent.
        if (now && pins) saveSynced(list, now, pins, now, base);
        again = true;
      } else if (saveSynced(list, remote, remote, now, base)) {
        if (!samePins(pins, remote)) restorers[list]?.();
      } else {
        // The page still shows its own list, so that is what later edits start from.
        saveSynced(list, pins ?? [], pins ?? [], now, base);
      }
    }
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
  unsaved.clear();
}
