// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import { looksLikeLocalPath } from "../../../../lib/local-path.ts";
import { mirrorPins, onPinsRestored } from "../../../../lib/pins-mirror.ts";

const KEY = "unsloth_pinned_models";

// "repoId" pins a whole non-GGUF repo, "repoId::quant" one GGUF quant.
export function pinKey(repoId: string, quant?: string): string {
  return quant ? `${repoId}::${quant}` : repoId;
}

export interface PinnedQuantEntry {
  repoId: string;
  quant: string;
}

export function makePinRank(
  pinned: readonly string[],
): (key: string) => number {
  const pinIndex = new Map(pinned.map((key, index) => [key, index]));
  return (key) => pinIndex.get(key) ?? Number.MAX_SAFE_INTEGER;
}

// Hub ids ignore case, but local paths keep it.
function foldPinId(id: string, local: boolean): string {
  return local ? id.trim() : id.trim().toLowerCase();
}

export function pinCoversId(pinned: readonly string[], id: string): boolean {
  const local = looksLikeLocalPath(id);
  const base = foldPinId(id, local);
  return pinned.some((key) => {
    const k = foldPinId(key, local);
    return k === base || k.startsWith(`${base}::`);
  });
}

export function makeRepoPinRank(
  pinned: readonly string[],
): (repoId: string) => number {
  const own = makePinRank(pinned);
  const covering = [new Map<string, number>(), new Map<string, number>()];
  pinned.forEach((key, index) => {
    for (const local of [false, true]) {
      const map = covering[Number(local)];
      const k = foldPinId(key, local);
      for (let at = k.indexOf("::"); at >= 0; at = k.indexOf("::", at + 1)) {
        if (!map.has(k.slice(0, at))) map.set(k.slice(0, at), index);
      }
      if (!map.has(k)) map.set(k, index);
    }
  });
  return (repoId) => {
    const rank = own(repoId);
    if (rank < Number.MAX_SAFE_INTEGER) return rank;
    const local = looksLikeLocalPath(repoId);
    return covering[Number(local)].get(foldPinId(repoId, local)) ?? Number.MAX_SAFE_INTEGER;
  };
}

export function pinDropAnchor(
  pinned: readonly string[],
  fromKey: string,
  targetKey: string,
  edge: "top" | "bottom",
): string | null {
  const from = pinned.indexOf(fromKey);
  const to = pinned.indexOf(targetKey);
  if (from < 0 || to < 0 || from === to) return null;
  const slot =
    from < to
      ? edge === "bottom"
        ? to
        : to - 1
      : edge === "top"
        ? to
        : to + 1;
  return slot === from ? null : (pinned[slot] ?? null);
}

export function pinnedQuantEntries(pinned: string[]): PinnedQuantEntry[] {
  const out: PinnedQuantEntry[] = [];
  for (const key of pinned) {
    const sep = key.indexOf("::");
    if (sep <= 0) continue;
    const repoId = key.slice(0, sep);
    const quant = key.slice(sep + 2);
    if (repoId && quant) out.push({ repoId, quant });
  }
  return out;
}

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

function writePinned(pinned: string[]): void {
  mirrorPins("pinned", pinned);
}

let dragSnapshot: string[] | null = null;

let dragExternalOrder: string[] | null = null;

function sameOrder(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((key, index) => key === b[index]);
}

interface PinnedModelsState {
  pinned: string[];
  togglePinned: (repoId: string, quant?: string) => void;
  unpinKeys: (keys: readonly string[]) => void;
  /** Also drops per-quant pins, else impossible to unpin. */
  unpinRepo: (repoId: string) => void;
  toggleRepoPinned: (repoId: string) => void;
  retargetLocalPins: (source: string, destination: string) => void;
  replacePinned: (fromKey: string, toKey: string) => void;
  movePinned: (fromKey: string, toKey: string) => void;
  /** Moves every pin behind one row. */
  movePinnedKeys: (keys: readonly string[], targetKey: string, edge: "top" | "bottom") => void;
  moveRepoPinned: (fromId: string, targetId: string, edge: "top" | "bottom") => void;
  beginPinnedDrag: () => void;
  /** Only the first of drop and dragend decides. */
  endPinnedDrag: (commit: boolean) => void;
}

export const usePinnedModelsStore = create<PinnedModelsState>((set, get) => ({
  pinned: readPinned(),
  togglePinned: (repoId, quant) =>
    set((state) => {
      const key = pinKey(repoId, quant);
      const next = state.pinned.includes(key)
        ? state.pinned.filter((id) => id !== key)
        : [key, ...state.pinned];
      writePinned(next);
      return { pinned: next };
    }),
  unpinKeys: (keys) =>
    set((state) => {
      const next = state.pinned.filter((key) => !keys.includes(key));
      if (next.length === state.pinned.length) return state;
      writePinned(next);
      return { pinned: next };
    }),
  unpinRepo: (repoId) =>
    set((state) => {
      const prefix = `${pinKey(repoId)}::`;
      const next = state.pinned.filter(
        (key) => key !== pinKey(repoId) && !key.startsWith(prefix),
      );
      if (next.length === state.pinned.length) return state;
      writePinned(next);
      return { pinned: next };
    }),
  toggleRepoPinned: (repoId) => {
    const { pinned } = get();
    if (!pinCoversId(pinned, repoId)) return get().togglePinned(repoId);
    if (looksLikeLocalPath(repoId)) return get().unpinRepo(repoId);
    const next = pinned.filter((key) => !pinCoversId([key], repoId));
    writePinned(next);
    set({ pinned: next });
  },
  retargetLocalPins: (source, destination) =>
    set((state) => {
      if (!source || !destination || source === destination) return state;
      const moved = state.pinned.map((key) => {
        if (!key.startsWith(source)) return key;
        const suffix = key.slice(source.length);
        return !suffix ||
          suffix.startsWith("/") ||
          suffix.startsWith("\\") ||
          suffix.startsWith("::")
          ? destination + suffix
          : key;
      });
      if (sameOrder(state.pinned, moved)) return state;
      const next = [...new Set(moved)];
      writePinned(next);
      return { pinned: next };
    }),
  replacePinned: (fromKey, toKey) =>
    set((state) => {
      if (!state.pinned.includes(fromKey) || fromKey === toKey) return state;
      const next = state.pinned.includes(toKey)
        ? state.pinned.filter((key) => key !== fromKey)
        : state.pinned.map((key) => (key === fromKey ? toKey : key));
      writePinned(next);
      return { pinned: next };
    }),
  movePinned: (fromKey, toKey) =>
    set((state) => {
      const from = state.pinned.indexOf(fromKey);
      const to = state.pinned.indexOf(toKey);
      if (from < 0 || to < 0 || from === to) return state;
      const next = [...state.pinned];
      next.splice(to, 0, ...next.splice(from, 1));
      if (dragSnapshot === null) writePinned(next);
      return { pinned: next };
    }),
  movePinnedKeys: (keys, targetKey, edge) =>
    set((state) => {
      const next = state.pinned.filter((key) => !keys.includes(key));
      const target = next.indexOf(targetKey);
      if (target < 0) return state;
      next.splice(
        edge === "bottom" ? target + 1 : target,
        0,
        ...state.pinned.filter((key) => keys.includes(key)),
      );
      if (sameOrder(state.pinned, next)) return state;
      writePinned(next);
      return { pinned: next };
    }),
  moveRepoPinned: (fromId, targetId, edge) =>
    set((state) => {
      const rank = makeRepoPinRank(state.pinned);
      const from = state.pinned[rank(fromId)];
      const targetIndex = rank(targetId);
      const target = state.pinned[targetIndex];
      if (!from || !target) return state;
      // A left-behind quant would keep the row's old rank.
      const isMoving = (key: string) =>
        from === fromId ? key === from : pinCoversId([key], fromId);
      if (isMoving(target)) return state;
      const next = state.pinned.filter((key) => !isMoving(key));
      const slot = state.pinned
        .slice(0, edge === "bottom" ? targetIndex + 1 : targetIndex)
        .filter((key) => !isMoving(key)).length;
      next.splice(slot, 0, ...state.pinned.filter(isMoving));
      if (sameOrder(state.pinned, next)) return state;
      writePinned(next);
      return { pinned: next };
    }),
  beginPinnedDrag: () =>
    set((state) => {
      dragSnapshot = [...state.pinned];
      dragExternalOrder = null;
      return state;
    }),
  endPinnedDrag: (commit) =>
    set((state) => {
      const snapshot = dragSnapshot;
      const external = dragExternalOrder;
      dragSnapshot = null;
      dragExternalOrder = null;
      if (snapshot === null) return state;
      const base = external ?? snapshot;
      if (commit) {
        if (sameOrder(base, state.pinned)) return state;
        writePinned(state.pinned);
        return state;
      }
      // A cancel writes nothing, so it must land on the stored order.
      if (sameOrder(base, state.pinned)) return state;
      return { pinned: base };
    }),
}));

function reloadPinned(): void {
  const next = readPinned();
  if (dragSnapshot !== null) dragExternalOrder = next;
  usePinnedModelsStore.setState({ pinned: next });
}

onPinsRestored("pinned", reloadPinned);

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key === KEY || event.key === null) reloadPinned();
  });
}
