// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type PinList = "pinned" | "connected" | "embedding";

const URL = "/api/settings/pinned-models";
const STORAGE_KEYS: Record<PinList, string> = {
  pinned: "unsloth_pinned_models",
  connected: "unsloth_pinned_connected_models",
  embedding: "unsloth_embedding_pins",
};

const restorers: Partial<Record<PinList, () => void>> = {};
// Writes wait for hydration so an empty list cannot overwrite the account's pins.
let hydrated = false;
let pending: Partial<Record<PinList, string[]>> = {};
let queue: Promise<void> = Promise.resolve();

async function request(init?: RequestInit): Promise<Response> {
  // Lazy so stores import where there is no auth module.
  const { authFetch } = await import("@/features/auth");
  return authFetch(URL, init);
}

function send(body: Partial<Record<PinList, string[]>>): void {
  queue = queue
    .then(async () => {
      const res = await request({
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) console.warn(`Saving pinned models failed (${res.status})`);
    })
    .catch((error: unknown) =>
      console.warn("Saving pinned models failed", error),
    );
}

export function onPinsRestored(list: PinList, restore: () => void): void {
  restorers[list] = restore;
}

export function mirrorPins(list: PinList, ids: readonly string[]): void {
  if (!hydrated) {
    pending[list] = [...ids];
    return;
  }
  send({ [list]: [...ids] });
}

function readLocal(key: string): string[] | null {
  try {
    const raw = localStorage.getItem(key);
    if (raw === null) return null;
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : null;
  } catch {
    return null;
  }
}

export async function hydratePins(): Promise<void> {
  if (hydrated) return;
  let server: Partial<Record<PinList, string[] | null>>;
  try {
    const res = await request();
    if (!res.ok) return;
    server = await res.json();
  } catch {
    return;
  }
  const seed: Partial<Record<PinList, string[]>> = {};
  for (const list of Object.keys(STORAGE_KEYS) as PinList[]) {
    const key = STORAGE_KEYS[list];
    const local = readLocal(key);
    const remote = server[list];
    if (local === null && Array.isArray(remote) && !(list in pending)) {
      try {
        localStorage.setItem(key, JSON.stringify(remote));
      } catch {
        continue;
      }
      restorers[list]?.();
    } else if (local !== null && remote == null) {
      seed[list] = local;
    }
  }
  hydrated = true;
  const body = { ...seed, ...pending };
  pending = {};
  if (Object.keys(body).length > 0) send(body);
}

export function pinsMirrorSettledForTests(): Promise<void> {
  return queue;
}

export function resetPinsMirrorForTests(): void {
  hydrated = false;
  pending = {};
  queue = Promise.resolve();
}
