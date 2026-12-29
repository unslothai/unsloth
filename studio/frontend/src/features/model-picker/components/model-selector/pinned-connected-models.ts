// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// pinned-models.ts's "::" would create phantom pins.

import { create } from "zustand";

import { mirrorPins, onPinsRestored } from "../../../../lib/pins-mirror.ts";

const KEY = "unsloth_pinned_connected_models";

function readPinned(): string[] {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(raw)
      ? raw.filter((v): v is string => typeof v === "string")
      : [];
  } catch {
    return [];
  }
}

type StoredRecord =
  | { readonly kind: "list"; readonly ids: string[] }
  | { readonly kind: "absent" }
  | { readonly kind: "unreadable" };

function storedRecord(): StoredRecord {
  let raw: string | null;
  try {
    raw = localStorage.getItem(KEY);
  } catch {
    return { kind: "unreadable" };
  }
  if (raw === null) return { kind: "absent" };
  try {
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed)
      ? {
          kind: "list",
          ids: parsed.filter((v): v is string => typeof v === "string"),
        }
      : { kind: "unreadable" };
  } catch {
    return { kind: "unreadable" };
  }
}

let storageWritable = true;
let unpersisted = new Set<string>();

function writePinned(
  before: readonly string[],
  pinned: string[],
  added: string | null = null,
): void {
  storePinned(pinned, added);
  mirrorPins("connected", before, pinned);
}

function storePinned(pinned: string[], added: string | null): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(pinned));
    storageWritable = true;
    unpersisted.clear();
    return;
  } catch {
    storageWritable = false;
  }
  const carried = new Set([...unpersisted].filter((id) => pinned.includes(id)));
  if (added !== null) carried.add(added);
  unpersisted = carried;
}

function ourPins(stored: readonly string[], present: readonly string[]): string[] {
  if (storageWritable) return [];
  return [...unpersisted].filter(
    (id) => !stored.includes(id) && !present.includes(id),
  );
}

function isOurs(id: string): boolean {
  return !storageWritable && unpersisted.has(id);
}

function retirePersisted(stored: readonly string[]): void {
  if (unpersisted.size === 0) return;
  for (const id of stored) unpersisted.delete(id);
}

function persistedBase(fallback: readonly string[]): string[] {
  const record = storedRecord();
  if (record.kind !== "list") {
    return record.kind === "absent" ? fallback.filter(isOurs) : [...fallback];
  }
  const stored = record.ids;
  retirePersisted(stored);
  if (storageWritable || unpersisted.size === 0) return stored;
  return rebaseOnStored(fallback);
}

// Writing on every dragenter would make a cancelled drag permanent.
let dragSnapshot: string[] | null = null;

function sameOrder(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((key, index) => key === b[index]);
}

function rebaseOnStored(order: readonly string[]): string[] {
  const record = storedRecord();
  if (record.kind !== "list") {
    return record.kind === "absent" ? order.filter(isOurs) : [...order];
  }
  const stored = record.ids;
  retirePersisted(stored);
  const added = stored.filter((id) => !order.includes(id));
  const kept = order.filter((id) => stored.includes(id) || isOurs(id));
  return [...ourPins(stored, [...added, ...kept]), ...added, ...kept];
}

interface PinnedConnectedModelsState {
  pinned: string[];
  togglePinnedConnected: (modelId: string) => void;
  movePinnedConnected: (fromId: string, toId: string) => void;
  beginPinnedConnectedDrag: () => void;
  endPinnedConnectedDrag: (commit: boolean) => void;
}

export const usePinnedConnectedModelsStore = create<PinnedConnectedModelsState>(
  (set) => ({
    pinned: readPinned(),
    togglePinnedConnected: (modelId) =>
      set((state) => {
        // Edit the record, or a newer peer pin is lost.
        const base = persistedBase(state.pinned);
        const unpinning = state.pinned.includes(modelId);
        const without = base.filter((id) => id !== modelId);
        const next = unpinning ? without : [modelId, ...without];
        writePinned(base, next, unpinning ? null : modelId);
        return { pinned: next };
      }),
    movePinnedConnected: (fromId, toId) =>
      set((state) => {
        const from = state.pinned.indexOf(fromId);
        const to = state.pinned.indexOf(toId);
        if (from < 0 || to < 0 || from === to) return state;
        const moved = [...state.pinned];
        moved.splice(to, 0, ...moved.splice(from, 1));
        if (dragSnapshot !== null) return { pinned: moved };
        const base = persistedBase(state.pinned);
        const next = rebaseOnStored(moved);
        writePinned(base, next);
        return { pinned: next };
      }),
    beginPinnedConnectedDrag: () =>
      set((state) => {
        dragSnapshot = [...state.pinned];
        return state;
      }),
    endPinnedConnectedDrag: (commit) =>
      set((state) => {
        const snapshot = dragSnapshot;
        dragSnapshot = null;
        if (snapshot === null) return state;
        const base = persistedBase(snapshot);
        if (commit && !sameOrder(snapshot, state.pinned)) {
          if (sameOrder(base, state.pinned)) return state;
          // Rebase, or a peer's mid-drag pin is erased.
          const next = rebaseOnStored(state.pinned);
          writePinned(base, next);
          return sameOrder(next, state.pinned) ? state : { pinned: next };
        }
        if (sameOrder(base, state.pinned)) return state;
        return { pinned: base };
      }),
  }),
);

function reloadFromRecord(): void {
  // Read storage, not event.newValue, which can hide a peer pin+unpin.
  const next = readPinned();
  retirePersisted(next);
  if (dragSnapshot !== null) return;
  usePinnedConnectedModelsStore.setState({
    pinned: persistedBase(usePinnedConnectedModelsStore.getState().pinned),
  });
}

onPinsRestored("connected", reloadFromRecord);

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key === KEY || event.key === null) reloadFromRecord();
  });
}
