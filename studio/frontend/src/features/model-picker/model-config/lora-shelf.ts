// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { AttachedLoraAdapter } from "./lora-adapter-args";

// The model's adapter list, switches and scales, written on every change. It is the source of truth
// for the LoRA section: the draft's llamaExtraArgs is rebuilt from it, so an unapplied switch survives
// a page reload (the draft itself is re-seeded from the loaded config).
const STORAGE_KEY = "unsloth.loraShelf.v1";

export interface ShelvedLora {
  path: string;
  scale: number;
  enabled: boolean;
}

export type LoraCollectionEntry = ShelvedLora;

function readAll(): Record<string, ShelvedLora[]> {
  try {
    const raw = globalThis.localStorage?.getItem(STORAGE_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : null;
    return parsed && typeof parsed === "object" ? (parsed as Record<string, ShelvedLora[]>) : {};
  } catch {
    return {};
  }
}

export function normalizeShelf(value: unknown): ShelvedLora[] {
  if (!Array.isArray(value)) {
    return [];
  }
  const seen = new Set<string>();
  const out: ShelvedLora[] = [];
  for (const item of value) {
    const path = typeof item?.path === "string" ? item.path.trim() : "";
    if (!path || seen.has(path)) {
      continue;
    }
    seen.add(path);
    const scale = Number(item.scale);
    out.push({ path, scale: Number.isFinite(scale) ? scale : 1, enabled: item.enabled !== false });
  }
  return out;
}

export function loadLoraShelf(modelKey: string): ShelvedLora[] {
  return normalizeShelf(readAll()[modelKey]);
}

export function saveLoraShelf(modelKey: string, shelf: readonly ShelvedLora[]): void {
  try {
    const all = readAll();
    if (shelf.length > 0) {
      all[modelKey] = normalizeShelf(shelf);
    } else {
      delete all[modelKey];
    }
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(all));
  } catch {
    // Storage full or blocked: the collection is a convenience, the attached set still loads.
  }
}

/** Shelf entries as saved, then attached adapters the shelf hasn't seen (an imported preset, hand-typed args). */
export function loraCollection(
  shelf: readonly ShelvedLora[],
  attached: readonly AttachedLoraAdapter[],
): LoraCollectionEntry[] {
  const live = new Map(attached.map((a) => [a.path, a.scale ?? 1]));
  const entries: LoraCollectionEntry[] = shelf.map((s) => ({ ...s }));
  const known = new Set(shelf.map((s) => s.path));
  for (const [path, scale] of live) {
    if (!known.has(path)) {
      entries.push({ path, scale, enabled: true });
    }
  }
  return entries;
}
