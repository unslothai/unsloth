// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { attachedLoraAdapters } from "./lora-adapter-args";
import { normalizeModelIdentity } from "./model-identity";

// The adapters each model remembers. llamaExtraArgs alone says which are on and at what scale, so
// this list must never be written back onto it: saved sets, imports and typed arguments also set it.
const STORAGE_KEY = "unsloth.loraShelf.v1";

export interface ShelvedLora {
  path: string;
  scale: number;
}

export interface LoraCollectionEntry extends ShelvedLora {
  enabled: boolean;
}

const listeners = new Set<() => void>();

export function subscribeLoraShelf(listener: () => void): () => void {
  listeners.add(listener);
  globalThis.addEventListener?.("storage", listener);
  return () => {
    listeners.delete(listener);
    globalThis.removeEventListener?.("storage", listener);
  };
}

/** Every model's stored list as text, so an unchanged list is an equal snapshot. */
export function loraShelfSnapshot(): string | null {
  try {
    return globalThis.localStorage?.getItem(STORAGE_KEY) ?? null;
  } catch {
    return null;
  }
}

function readAll(): Record<string, unknown> {
  try {
    const raw = loraShelfSnapshot();
    const parsed: unknown = raw ? JSON.parse(raw) : null;
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

export function normalizeShelf(value: unknown): ShelvedLora[] {
  if (!Array.isArray(value)) {
    return [];
  }
  const byPath = new Map<string, ShelvedLora>();
  for (const item of value) {
    const path = typeof item?.path === "string" ? item.path.trim() : "";
    if (path && !byPath.has(path)) {
      byPath.set(path, { path, scale: Number.isFinite(item.scale) ? item.scale : 1 });
    }
  }
  return [...byPath.values()];
}

export function loadLoraShelf(modelKey: string): ShelvedLora[] {
  return normalizeShelf(readAll()[normalizeModelIdentity(modelKey)]);
}

export function saveLoraShelf(modelKey: string, shelf: readonly ShelvedLora[]): void {
  try {
    const all = readAll();
    const key = normalizeModelIdentity(modelKey);
    if (shelf.length > 0) {
      all[key] = normalizeShelf(shelf);
    } else {
      delete all[key];
    }
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(all));
  } catch {
    // Storage full or blocked: only switched-off adapters are forgotten.
  }
  for (const listener of listeners) {
    listener();
  }
}

/** Remembered adapters, on when ARGS attach them, then any attached adapter not remembered yet. */
export function loraCollection(
  shelf: readonly ShelvedLora[],
  args: readonly string[] | null | undefined,
): LoraCollectionEntry[] {
  const live = new Map(attachedLoraAdapters(args).map((a) => [a.path, a.scale ?? 1]));
  const known = new Set(shelf.map((s) => s.path));
  return [
    ...shelf.map(({ path, scale }) => ({
      path,
      scale: live.get(path) ?? scale,
      enabled: live.has(path),
    })),
    ...[...live]
      .filter(([path]) => !known.has(path))
      .map(([path, scale]) => ({ path, scale, enabled: true })),
  ];
}
