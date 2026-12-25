// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MediaScope } from "./media-catalog.ts";

export interface SavedModelSettings {
  steps: number;
  guidance: number;
  width?: number;
  height?: number;
}

interface SavedRow extends SavedModelSettings {
  model: string;
}

type SavedByModel = Record<MediaScope, ReadonlyMap<string, SavedModelSettings>>;

const nothingSaved = (): SavedByModel => ({
  image: new Map(),
  video: new Map(),
});
let saved = nothingSaved();
const listeners = new Set<() => void>();

export function subscribeSavedSettings(listener: () => void): () => void {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}

// Every quant of a checkpoint shares its settings.
const QUANT =
  /[-_.](?:ud-)?(?:i?q\d+(?:_[a-z0-9]+)*|b?f(?:16|32)|fp\d+)(?=\.gguf$)/i;

/** One spelling per checkpoint: a file is picked by its own path, then reported as folder plus file name. */
export function savedModelId(repoId: string, filename?: string | null): string {
  const slashed = (text: string) =>
    text.trim().replace(/\\/g, "/").replace(/\/+$/, "");
  const repo = slashed(repoId);
  const file = slashed(filename ?? "");
  const holdsFile =
    !file || `/${repo}`.toLowerCase().endsWith(`/${file}`.toLowerCase());
  return (holdsFile ? repo : `${repo}/${file}`).replace(QUANT, "");
}

export function savedSettingsFor(
  kind: MediaScope,
  repoId: string,
  filename?: string | null,
): SavedModelSettings | null {
  return saved[kind].get(savedModelId(repoId, filename).toLowerCase()) ?? null;
}

/** The server's answer replaces every row; anything but its shape clears them. */
export function setSavedSettings(answer: unknown): void {
  const lists = (answer ?? {}) as Partial<Record<MediaScope, SavedRow[]>>;
  saved = nothingSaved();
  for (const kind of ["image", "video"] as const) {
    const rows = Array.isArray(lists[kind]) ? lists[kind] : [];
    saved[kind] = new Map(
      rows.map(({ model, ...settings }) => [
        savedModelId(model).toLowerCase(),
        settings,
      ]),
    );
  }
  for (const listener of listeners) listener();
}
