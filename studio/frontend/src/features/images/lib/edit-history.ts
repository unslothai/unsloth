// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GalleryImage } from "../api";

type Sourced = Pick<GalleryImage, "id" | "sources">;

export function hasVersions(image: Sourced, loaded: readonly Sourced[]): boolean {
  return Boolean(image.sources?.init?.id) || loaded.some((other) => other.sources?.init?.id === image.id);
}

export interface RestoreSlots {
  init: string | null;
  mask: string | null;
  marks: string | null;
  references: string[];
}

export function restorableSlots(image: Sourced): RestoreSlots | null {
  const { sources } = image;
  if (!sources?.init) return null;
  return {
    init: "init",
    mask: sources.mask ? "mask" : null,
    marks: sources.marks ? "marks" : null,
    references: (sources.references ?? []).map((_, i) => `references-${i}`),
  };
}

export function versionPath(versions: readonly GalleryImage[], id: string): Set<string> {
  const parents = new Map(versions.map((v) => [v.id, v.parent_id ?? null]));
  const path = new Set<string>();
  for (let at: string | null | undefined = id; at && parents.has(at) && !path.has(at); at = parents.get(at)) path.add(at);
  return path;
}
