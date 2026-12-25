// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LibraryItem } from "@/features/library";

export type WallMedia = "image" | "video" | "audio";
export type WallFilter = "all" | WallMedia | "favorites";

export const wallMedia = (id: string): WallMedia | null => {
  const kind = id.slice(0, id.indexOf(":"));
  return kind === "image" || kind === "video" || kind === "audio" ? kind : null;
};

const AUDIO_RATIO = 2.3;

export function wallRatio(item: LibraryItem): number {
  const kind = wallMedia(item.id);
  if (kind === "audio") return AUDIO_RATIO;
  const { width, height } = item.media ?? {};
  if (width && height) return width / height;
  return kind === "video" ? 16 / 9 : 1;
}

export const wallPrompt = (item: LibraryItem): string =>
  item.media?.prompt || item.name.replace(/\.[a-z0-9]{2,4}$/i, "");

/** Generated media, newest first. A split song is one tile, not one per stem. */
export function wallItems(
  items: readonly LibraryItem[],
  filter: WallFilter,
  query: string,
  favorites: ReadonlySet<string>,
): LibraryItem[] {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const groups = new Set<string>();
  return items
    .filter((item) => {
      const media = wallMedia(item.id);
      if (!media || item.source !== "generated" || item.archived) return false;
      if (
        filter === "favorites"
          ? !favorites.has(item.id)
          : filter !== "all" && filter !== media
      )
        return false;
      if (words.length === 0) return true;
      const text = `${wallPrompt(item)} ${item.name}`.toLowerCase();
      return words.every((word) => text.includes(word));
    })
    .sort((a, b) => b.createdAt - a.createdAt)
    .filter((item) => {
      const group = item.audio?.groupId;
      if (!group) return true;
      if (groups.has(group)) return false;
      groups.add(group);
      return true;
    });
}
